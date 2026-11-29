"""验收测试：一致性、1 KiB 限额、中断续写、幂等重发、分片端行为。"""
import json

import numpy as np
import pytest

from conftest import (PARAM_DIR, confirmed, configure, coord_app_mod,
                      load_param_dicts, shard_app_mod, step, weights_mod)
from reference import reference_sequence

PROMPT = [3, 1, 4, 1, 5, 9, 2, 6]
SEED = 42


# ---------- 样例参数 ----------

def test_uniform_params():
    pds = load_param_dicts("uniform")
    full = pds[0]["weights"] + pds[1]["weights"]
    assert len(full) == 4096
    assert all(w == 1 for w in full)  # 等权、正整数
    assert [pds[0]["start"], pds[0]["end"], pds[1]["start"], pds[1]["end"]] == [0, 2048, 2048, 4096]


def test_head90_params():
    pds = load_param_dicts("head90")
    full = pds[0]["weights"] + pds[1]["weights"]
    assert len(full) == 4096
    assert len(set(full)) == 4096          # 权重互异
    assert all(isinstance(w, int) and w > 0 for w in full)
    assert sum(full) == 1_000_000_000
    assert full[0] == 900_000_000          # 头词占九成


# ---------- 分片端单元行为 ----------

def make_shard(weight_set="uniform", index=0):
    app = shard_app_mod.create_app(param_dir=PARAM_DIR, shard_index=index,
                                   weight_set=weight_set)
    return app.test_client()


def test_shard_top_uniform():
    c = make_shard("uniform", 0)
    r = c.post("/api/top", json={"prefix": [1, 2], "limit": 4}).get_json()
    assert r["start"] == 0 and r["end"] == 2048
    assert r["total"] == 2048
    assert r["entries"] == [[1, 2048]]
    assert r["next"] == 0


def test_shard_top_head90_pagination():
    c = make_shard("head90", 0)
    r = c.post("/api/top", json={"prefix": [], "limit": 1}).get_json()
    assert r["entries"] == [[900_000_000, 1]]
    assert r["next"] == 20324 + 2 * 2047  # 本片次大权重
    r2 = c.post("/api/top", json={"prefix": [], "limit": 2, "maxw": r["next"] + 1}).get_json()
    assert r2["entries"][0][0] == r["next"]
    # 翻到尾后 next 归零
    r3 = c.post("/api/top", json={"prefix": [], "limit": 4096}).get_json()
    assert r3["next"] == 0 and len(r3["entries"]) == 2048


def test_shard_pick_matches_bruteforce():
    c = make_shard("uniform", 1)
    # uniform 片 B：权重档 1 内按词号升序第 rank 个 = 2048 + rank
    for rank, expect in [(0, 2048), (100, 2148), (1638, 3686)]:
        r = c.post("/api/pick", json={"prefix": [], "w": 1, "rank": rank})
        assert r.get_json()["token"] == expect
    # 越界报错
    assert c.post("/api/pick", json={"prefix": [], "w": 1, "rank": 2048}).status_code == 400


def test_shard_prefix_boost_changes_weights(tmp_path):
    # 可替换参数：带前缀增益的小词表，验证“按已确认前缀计算”
    data = {"set": "toy", "vocab": 8, "start": 0, "end": 4, "kind": "table",
            "prefix_boost": 5, "weights": [10, 20, 30, 40]}
    path = tmp_path / "toy_0.json"
    path.write_text(json.dumps(data))
    c = make_shard("uniform", 0)
    r = c.post("/admin/load", json={"path": str(path)}).get_json()
    assert r["set"] == "toy"
    t0 = c.post("/api/top", json={"prefix": [], "limit": 8}).get_json()
    t1 = c.post("/api/top", json={"prefix": [2, 2, 7], "limit": 8}).get_json()
    assert t0["total"] == 100
    assert t1["total"] == 110  # 词 2 在前缀出现两次：+10；词 7 不在本片
    assert t1["entries"][0] == [40, 2]  # 词 2: 30+10=40，与词 3 的 40 并列


def test_shard_suspend_blocks_api():
    c = make_shard("uniform", 0)
    assert c.post("/api/top", json={"prefix": [], "limit": 1}).status_code == 200
    c.post("/admin/suspend")
    assert c.post("/api/top", json={"prefix": [], "limit": 1}).status_code == 503
    assert c.get("/health").get_json()["suspended"] is True  # 管理端点仍可用
    c.post("/admin/resume")
    assert c.post("/api/top", json={"prefix": [], "limit": 1}).status_code == 200


# ---------- 分布式与整表一致性 ----------

@pytest.mark.parametrize("weight_set", ["uniform", "head90"])
@pytest.mark.parametrize("p", [0.5, 0.9, 0.99, 1.0])
@pytest.mark.parametrize("seed", [0, 42, 2026])
def test_distributed_matches_whole_table(shard_urls, weight_set, p, seed):
    url_a, url_b = shard_urls(weight_set)
    client = coord_app_mod.create_app(url_a, url_b).test_client()
    configure(client, prompt=PROMPT, seed=seed, p=p, budget=1 << 20)
    got = []
    for _ in range(8):
        r = step(client)
        assert r["ok"], r
        got.append(r["token"])
    exp = reference_sequence(load_param_dicts(weight_set), PROMPT, seed, p, 8)
    assert got == exp


# ---------- 1 KiB 限额 ----------

@pytest.mark.parametrize("weight_set", ["uniform", "head90"])
def test_p09_within_1kib(shard_urls, weight_set):
    url_a, url_b = shard_urls(weight_set)
    client = coord_app_mod.create_app(url_a, url_b).test_client()
    prompt = list(range(16))  # 顶格 16 个提示词号
    configure(client, prompt=prompt, seed=SEED, p=0.9, budget=1024)
    exp = reference_sequence(load_param_dicts(weight_set), prompt, SEED, 0.9, 4)
    for i in range(4):
        r = step(client)
        assert r["ok"], r
        assert r["token"] == exp[i]
        assert r["attempt"]["bytes"] <= 1024, r["attempt"]  # 1 KiB 内出词


# ---------- 限额不足：状态照旧，提额后续算 ----------

def test_budget_insufficient_then_raise(coord_client):
    configure(coord_client, prompt=PROMPT, seed=SEED, p=0.9, budget=1024)
    first = step(coord_client)
    assert first["ok"]
    # 额度压到 16B：一步也走不完
    configure(coord_client, budget=16)
    r = step(coord_client)
    assert not r["ok"] and r["attempt"]["error"]["kind"] == "budget_exceeded"
    assert r["attempt"]["bytes"] <= 16  # 失败也不得超额
    assert confirmed(coord_client) == [first["token"]]  # 已确认词号照旧
    # 调高额度后继续，序列仍与整表一致（抽样进度未被失败消耗）
    configure(coord_client, budget=1024)
    exp = reference_sequence(load_param_dicts("uniform"), PROMPT, SEED, 0.9, 4)
    assert [first["token"]] == exp[:1]
    for i in range(1, 4):
        r = step(coord_client)
        assert r["ok"] and r["token"] == exp[i]


# ---------- 分片中断：状态照旧，恢复后续算 ----------

def test_shard_suspend_resume_continuation(coord_client):
    configure(coord_client, prompt=PROMPT, seed=SEED, p=0.9, budget=1024)
    for _ in range(2):
        assert step(coord_client)["ok"]
    # 停止分片 B：尝试失败，已确认词号与抽样进度照旧
    coord_client.post("/api/shard/B/suspend")
    r = step(coord_client)
    assert not r["ok"] and r["attempt"]["error"]["kind"] == "shard_unavailable"
    assert len(confirmed(coord_client)) == 2
    # 恢复后两片按同一已确认前缀续算，序列与整表一致
    coord_client.post("/api/shard/B/resume")
    exp = reference_sequence(load_param_dicts("uniform"), PROMPT, SEED, 0.9, 5)
    for i in range(2, 5):
        r = step(coord_client)
        assert r["ok"] and r["token"] == exp[i]


# ---------- 幂等：重发已确认的一步返回原词号 ----------

def test_resend_confirmed_step(coord_client):
    configure(coord_client, prompt=PROMPT, seed=SEED, p=0.9, budget=1024)
    toks = [step(coord_client)["token"] for _ in range(3)]
    r = step(coord_client, index=1)
    assert r["ok"] and r["cached"] and r["token"] == toks[1]
    assert r["attempt"]["bytes"] == 0  # 零通信
    # 越序请求报错
    r = coord_client.post("/api/step", json={"index": 9})
    assert r.status_code == 409


# ---------- 换参数组 ----------

def test_switch_weight_set(coord_client):
    configure(coord_client, prompt=PROMPT, seed=SEED, p=0.9, budget=1024)
    assert step(coord_client)["ok"]
    r = coord_client.post("/api/weightset", json={"set": "head90"}).get_json()
    assert r["ok"] and r["state"]["weight_set"] == "head90"
    assert r["state"]["confirmed"] == []  # 换组后序列重置
    exp = reference_sequence(load_param_dicts("head90"), PROMPT, SEED, 0.9, 3)
    for i in range(3):
        r = step(coord_client)
        assert r["ok"] and r["token"] == exp[i]
