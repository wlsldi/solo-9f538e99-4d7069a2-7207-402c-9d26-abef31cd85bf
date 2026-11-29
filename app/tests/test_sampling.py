"""验收测试：一致性、1 KiB 限额满 256 词、增量同步纪律、中断续写、
分片重启恢复、幂等重发、分片端行为。"""
import json
import os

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


def test_boost_params():
    pds = load_param_dicts("boost")
    assert all(pd["prefix_boost"] == 3 for pd in pds)
    full = pds[0]["weights"] + pds[1]["weights"]
    assert full == [(i % 5) + 1 for i in range(4096)]


# ---------- 分片端单元行为 ----------

def make_shard(weight_set="uniform", index=0, state_dir=None):
    app = shard_app_mod.create_app(param_dir=PARAM_DIR, shard_index=index,
                                   weight_set=weight_set, state_dir=state_dir)
    return app.test_client()


def _full_sync(c, epoch, prefix):
    return c.post("/api/sync", json={"mode": "full", "epoch": epoch,
                                     "prefix": prefix})


def test_shard_requires_sync_before_top(tmp_path):
    c = make_shard("uniform", 0, str(tmp_path))
    # 未同步前缀直接查权重：409，不返回任何权重信息
    r = c.post("/api/top", json={"epoch": 1, "length": 0, "limit": 1})
    assert r.status_code == 409
    assert _full_sync(c, 7, []).status_code == 200
    r = c.post("/api/top", json={"epoch": 7, "length": 0, "limit": 4}).get_json()
    assert r["start"] == 0 and r["total"] == 2048
    assert r["entries"] == [[1, 2048]] and r["next"] == 0
    assert r["epoch"] == 7 and r["prefix_len"] == 0


def test_shard_top_head90_pagination(tmp_path):
    c = make_shard("head90", 0, str(tmp_path))
    _full_sync(c, 1, [])
    r = c.post("/api/top", json={"epoch": 1, "length": 0, "limit": 1}).get_json()
    assert r["entries"] == [[900_000_000, 1]]
    assert r["next"] == 20324 + 2 * 2047  # 本片次大权重
    r2 = c.post("/api/top", json={"epoch": 1, "length": 0, "limit": 2,
                                  "maxw": r["next"] + 1}).get_json()
    assert r2["entries"][0][0] == r["next"]
    r3 = c.post("/api/top", json={"epoch": 1, "length": 0, "limit": 4096}).get_json()
    assert r3["next"] == 0 and len(r3["entries"]) == 2048


def test_shard_pick_matches_bruteforce(tmp_path):
    c = make_shard("uniform", 1, str(tmp_path))
    _full_sync(c, 3, [])
    # uniform 片 B：权重档 1 内按词号升序第 rank 个 = 2048 + rank
    for rank, expect in [(0, 2048), (100, 2148), (1638, 3686)]:
        r = c.post("/api/pick", json={"epoch": 3, "length": 0,
                                      "w": 1, "rank": rank})
        assert r.get_json()["token"] == expect
    # 越界报错
    assert c.post("/api/pick", json={"epoch": 3, "length": 0,
                                     "w": 1, "rank": 2048}).status_code == 400


def test_shard_prefix_boost_changes_weights(tmp_path):
    # 可替换参数：带前缀增益的小词表，验证“按已确认前缀计算”
    data = {"set": "toy", "vocab": 8, "start": 0, "end": 4, "kind": "table",
            "prefix_boost": 5, "weights": [10, 20, 30, 40]}
    path = tmp_path / "toy_0.json"
    path.write_text(json.dumps(data))
    c = make_shard("uniform", 0, str(tmp_path))
    r = c.post("/admin/load", json={"path": str(path)}).get_json()
    assert r["set"] == "toy"
    # 热替换后已同步前缀被清空，须重新同步
    assert c.post("/api/top", json={"epoch": 1, "length": 0,
                                    "limit": 1}).status_code == 409
    _full_sync(c, 1, [])
    t0 = c.post("/api/top", json={"epoch": 1, "length": 0, "limit": 8}).get_json()
    # 增量同步 [2,2,7]（7 在别的片，本片只落 2,2）
    for pos, tok in enumerate([2, 2, 7]):
        rr = c.post("/api/sync", json={"mode": "incr", "epoch": 1,
                                       "pos": pos, "token": tok})
        assert rr.status_code == 200
    t1 = c.post("/api/top", json={"epoch": 1, "length": 3, "limit": 8}).get_json()
    assert t0["total"] == 100
    assert t1["total"] == 110  # 词 2 在前缀出现两次：+10；词 7 不在本片
    assert t1["entries"][0] == [40, 2]  # 词 2: 30+10=40，与词 3 的 40 并列


def test_shard_incr_idempotent_no_double_boost(tmp_path):
    c = make_shard("boost", 0, str(tmp_path))
    _full_sync(c, 5, [2])
    # 第一次 incr：位置 1 同步词号 2
    r1 = c.post("/api/sync", json={"mode": "incr", "epoch": 5,
                                   "pos": 1, "token": 2})
    assert r1.get_json()["prefix_len"] == 2
    # 断线重放同一位置同一词号：幂等 no-op，长度不变
    r2 = c.post("/api/sync", json={"mode": "incr", "epoch": 5,
                                   "pos": 1, "token": 2})
    assert r2.status_code == 200 and r2.get_json()["prefix_len"] == 2
    # 同位置换词号：冲突 409
    r3 = c.post("/api/sync", json={"mode": "incr", "epoch": 5,
                                   "pos": 1, "token": 9})
    assert r3.status_code == 409
    # 跳位置（缺口）：409，不允许逐词补历史
    r4 = c.post("/api/sync", json={"mode": "incr", "epoch": 5,
                                   "pos": 9, "token": 0})
    assert r4.status_code == 409
    # 权重只加了一次 incr 增益：词 2 基础权重 3，提示词中出现一次（+3）、
    # incr 又出现一次（+3），共 9；重放未再加权，故仍是 9 而不是 12
    t = c.post("/api/top", json={"epoch": 5, "length": 2, "limit": 1}).get_json()
    assert t["entries"][0] == [9, 1]


def test_shard_persists_prefix_across_restart(tmp_path):
    state_dir = str(tmp_path)
    c1 = make_shard("boost", 0, state_dir)
    _full_sync(c1, 11, [1, 2, 3])
    c1.post("/api/sync", json={"mode": "incr", "epoch": 11,
                               "pos": 3, "token": 1})
    assert os.path.exists(os.path.join(state_dir, "prefix_state.json"))
    # 用同一落盘目录“重启进程”：新 app 实例自动恢复已同步前缀
    c2 = make_shard("boost", 0, state_dir)
    h = c2.get("/health").get_json()
    assert h["epoch"] == 11 and h["prefix_len"] == 4
    # 无需任何同步即可直接按恢复的前缀作答
    r = c2.post("/api/top", json={"epoch": 11, "length": 4, "limit": 1})
    assert r.status_code == 200


def test_shard_suspend_blocks_api(tmp_path):
    c = make_shard("uniform", 0, str(tmp_path))
    _full_sync(c, 1, [])
    assert c.post("/api/top", json={"epoch": 1, "length": 0,
                                    "limit": 1}).status_code == 200
    c.post("/admin/suspend")
    assert c.post("/api/top", json={"epoch": 1, "length": 0,
                                    "limit": 1}).status_code == 503
    assert c.get("/health").get_json()["suspended"] is True  # 管理端点仍可用
    c.post("/admin/resume")
    assert c.post("/api/top", json={"epoch": 1, "length": 0,
                                    "limit": 1}).status_code == 200


# ---------- 分布式与整表一致性 ----------

@pytest.mark.parametrize("weight_set", ["uniform", "head90", "boost"])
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


# ---------- 验收：p=0.9、1 KiB 额度，两组各满 256 词 ----------

@pytest.mark.parametrize("weight_set", ["uniform", "head90"])
def test_p09_256_words_within_1kib(shard_urls, weight_set):
    url_a, url_b = shard_urls(weight_set)
    client = coord_app_mod.create_app(url_a, url_b).test_client()
    prompt = list(range(16))  # 顶格 16 个提示词号
    configure(client, prompt=prompt, seed=SEED, p=0.9, budget=1024)
    exp = reference_sequence(load_param_dicts(weight_set), prompt, SEED, 0.9, 256)
    max_bytes = 0
    for i in range(256):
        r = step(client)
        assert r["ok"], f"第 {i} 步失败: {r}"
        assert r["token"] == exp[i]
        assert r["attempt"]["bytes"] <= 1024, r["attempt"]  # 单步绝不超 1 KiB
        max_bytes = max(max_bytes, r["attempt"]["bytes"])
    assert len(confirmed(client)) == 256
    # 留有余量：稳态每步 5 条小消息（2 sync + 2 top + 1 pick）
    assert max_bytes < 900, max_bytes


def test_sync_discipline_full_then_one_incr(shard_urls):
    url_a, url_b = shard_urls("uniform")
    client = coord_app_mod.create_app(url_a, url_b).test_client()
    configure(client, prompt=PROMPT, seed=SEED, p=0.9, budget=1024)
    # 第一步：每片恰好一条 full 同步（携带整段提示词），无 incr
    r1 = step(client)
    assert r1["ok"]
    syncs1 = [m for m in r1["attempt"]["messages"] if m["op"] == "sync"]
    assert len(syncs1) == 2
    # 稳态步：每片至多一条 incr，且请求体很小（只含 pos/token/epoch/mode）
    r2 = step(client)
    assert r2["ok"]
    incrs = [m for m in r2["attempt"]["messages"] if m["op"] == "sync"]
    assert len(incrs) == 2 and all(m["req"] < 80 for m in incrs)
    # 稳态步任何消息都不得再携带整段前缀：top/pick 请求只含 epoch/length
    for m in r2["attempt"]["messages"]:
        assert m["req"] < 80
    # 同步也计入额度：5 条消息字节之和等于本步计量
    assert sum(m["req"] + m["resp"] for m in r2["attempt"]["messages"]) \
        == r2["attempt"]["bytes"]


# ---------- 限额不足：状态照旧，提额续算 ----------

def test_budget_insufficient_then_raise(coord_client):
    configure(coord_client, prompt=PROMPT, seed=SEED, p=0.9, budget=1024)
    first = step(coord_client)
    assert first["ok"]
    # 额度压到 16B：连一条同步都发不完
    configure(coord_client, budget=16)
    r = step(coord_client)
    assert not r["ok"] and r["attempt"]["error"]["kind"] == "budget_exceeded"
    assert r["attempt"]["bytes"] <= 16  # 失败也不得超额
    assert confirmed(coord_client) == [first["token"]]  # 已确认词号照旧
    # 调高额度后继续，序列仍与整表一致（抽样进度未被失败消耗，同步不重复加权）
    configure(coord_client, budget=1024)
    exp = reference_sequence(load_param_dicts("uniform"), PROMPT, SEED, 0.9, 4)
    assert [first["token"]] == exp[:1]
    for i in range(1, 4):
        r = step(coord_client)
        assert r["ok"] and r["token"] == exp[i]


# ---------- 分片中断：状态照旧，恢复后续算，重试不重复加权 ----------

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


def test_failed_retry_does_not_double_boost(shard_urls):
    # 带前缀增益的参数组：incr 断线重放若重复加权，序列就会偏离整表参照。
    # boost 组权重档位多，p=0.9 单步需翻页，基线额度放宽（256 词 1 KiB 的
    # 硬性验收只针对 uniform/head90 两组）。
    url_a, url_b = shard_urls("boost")
    client = coord_app_mod.create_app(url_a, url_b).test_client()
    configure(client, prompt=PROMPT, seed=SEED, p=0.9, budget=4096)
    assert step(client)["ok"]
    # 小到只够同步、不够查权重的额度：制造“同步已落盘、本步仍失败”
    configure(client, budget=200)
    r = step(client)
    assert not r["ok"]
    configure(client, budget=4096)
    exp = reference_sequence(load_param_dicts("boost"), PROMPT, SEED, 0.9, 6)
    got = []
    for _ in range(5):
        rr = step(client)
        assert rr["ok"], rr
        got.append(rr["token"])
    assert got == exp[1:]  # 重试位置未被重复加权，逐词与整表一致


# ---------- 真实进程级重启：从落盘前缀恢复，不逐词重读 ----------

def test_shard_process_restart_recovers_prefix(shard_urls, tmp_path):
    state_a, state_b = str(tmp_path / "a"), str(tmp_path / "b")
    url_a, url_b = shard_urls("uniform", state_dirs=(state_a, state_b))
    client = coord_app_mod.create_app(url_a, url_b).test_client()
    configure(client, prompt=PROMPT, seed=SEED, p=0.9, budget=1024)
    for _ in range(6):
        assert step(client)["ok"]
    assert len(confirmed(client)) == 6

    # 重启分片 B：新进程指向同一落盘目录（等价 docker compose restart，
    # 命名卷保留 /state）
    from conftest import ShardServer
    new_b = ShardServer(1, "uniform", state_b)
    try:
        h = new_b.app.test_client().get("/health").get_json()
        # 同步发生在每步采样之前：6 步确认后，落盘前缀 = 8 提示词 + 5 个
        # 已同步确认词（第 6 个词将在下一步采样前同步）
        assert h["epoch"] is not None and h["prefix_len"] == len(PROMPT) + 5
        # 协调端不重启；下一步须在原 1 KiB 额度内出词。新进程落后一个词号，
        # 只补一条 incr，不重发任何历史前缀
        r = step(client)
        assert r["ok"], r
        assert r["attempt"]["bytes"] <= 1024
        b_sync = [m for m in r["attempt"]["messages"]
                  if m["op"] == "sync" and m["shard"] == "B"]
        assert len(b_sync) == 1 and b_sync[0]["req"] < 80
        exp = reference_sequence(load_param_dicts("uniform"),
                                 PROMPT, SEED, 0.9, 8)
        assert r["token"] == exp[6]
        rr = step(client)
        assert rr["ok"] and rr["token"] == exp[7]
        # 稳态下每片每步仍是一条只含新词号的 incr，不重发旧前缀
        b_sync2 = [m for m in rr["attempt"]["messages"]
                   if m["op"] == "sync" and m["shard"] == "B"]
        assert len(b_sync2) == 1 and b_sync2[0]["req"] < 80

        # 再重启一次且不落后（重启发生在某步成功之后、下一步之前）：
        # 重启后该片已从落盘恢复到与 watermark 相同的前缀。此时用一个必失败的
        # 小额度制造重试（同步已落盘、查权重超额），恢复额度后重试该步——
        # 该片 watermark 已匹配目标前缀，重试探须零 sync。
        new_b2 = ShardServer(1, "uniform", state_b)
        try:
            # 额度够两条 incr 落盘、但不够随后的 top：制造“同步已确认、
            # 本步仍失败”的重试场景（稳态两条 sync 约 290B）
            configure(client, budget=350)
            rf = step(client)
            assert not rf["ok"] and \
                rf["attempt"]["error"]["kind"] == "budget_exceeded"
            assert any(m["op"] == "sync" and m["shard"] == "B"
                       for m in rf["attempt"]["messages"])
            configure(client, budget=1024)
            r2 = step(client)
            assert r2["ok"] and r2["attempt"]["bytes"] <= 1024
            b_sync3 = [m for m in r2["attempt"]["messages"]
                       if m["op"] == "sync" and m["shard"] == "B"]
            assert b_sync3 == []  # 落盘前缀已到位，重试零同步、不重读历史
        finally:
            new_b2.stop()
    finally:
        new_b.stop()


# ---------- 同步水位回滚与缺口拒绝 ----------

def test_failed_first_sync_keeps_watermark_for_full_retry(shard_urls):
    # 首步额度连一条 full 同步都发不出去：失败不得推进水位，
    # 提额后重试仍走 full（请求体含整段提示词，比 incr 大）
    url_a, url_b = shard_urls("uniform")
    client = coord_app_mod.create_app(url_a, url_b).test_client()
    configure(client, prompt=PROMPT, seed=SEED, p=0.9, budget=30)
    rf = step(client)
    assert not rf["ok"] and rf["attempt"]["error"]["kind"] == "budget_exceeded"
    configure(client, budget=1024)
    r = step(client)
    assert r["ok"]
    syncs = [m for m in r["attempt"]["messages"] if m["op"] == "sync"]
    assert len(syncs) == 2 and all(m["req"] > 60 for m in syncs)  # full 体积
    exp = reference_sequence(load_param_dicts("uniform"), PROMPT, SEED, 0.9, 1)
    assert r["token"] == exp[0]


def test_prefix_gap_is_rejected_no_history_replay(tmp_path):
    # 分片落盘前缀与协调端目标差距 >1（模拟重启丢状态）：协调端报 prefix_gap，
    # 绝不逐词重读历史，且 RNG 进度原样保留
    from conftest import ShardServer
    sa = ShardServer(0, "uniform", str(tmp_path / "s0"))
    sb = ShardServer(1, "uniform", str(tmp_path / "s1"))
    try:
        # 两片只同步提示词（8 个词）
        for srv in (sa, sb):
            r = srv.app.test_client().post(
                "/api/sync", json={"mode": "full", "epoch": 1, "prefix": PROMPT})
            assert r.status_code == 200
        import numpy as np
        from sampler import AttemptError, ShardClient, distributed_step
        cls = [ShardClient("A", sa.url), ShardClient("B", sb.url)]
        # 协调端目标前缀 11 词，但水位显示分片只同步到 9 词（落后 2 个，
        # 模拟重启丢失最后两个 incr）：差距 >1，须判 prefix_gap
        wm = {cls[0]: {"epoch": 1, "prefix_len": len(PROMPT) + 1},
              cls[1]: {"epoch": 1, "prefix_len": len(PROMPT) + 1}}
        rng = np.random.default_rng(SEED)
        full = PROMPT + [100, 200, 300]
        with pytest.raises(AttemptError) as ei:
            distributed_step(cls, full, len(PROMPT), 0.9, 4096, rng,
                             epoch=1, watermarks=wm)
        assert ei.value.kind == "prefix_gap"
        assert ei.value.meter.used == 0  # 本地判失败，未发任何消息
        # 失败不消耗随机数：RNG 状态与全新生成器一致
        rng2 = np.random.default_rng(SEED)
        assert rng.bit_generator.state == rng2.bit_generator.state
    finally:
        sa.stop()
        sb.stop()


# ---------- 幂等：重发已确认的一步返回原词号、零通信 ----------

def test_resend_confirmed_step(coord_client):
    configure(coord_client, prompt=PROMPT, seed=SEED, p=0.9, budget=1024)
    toks = [step(coord_client)["token"] for _ in range(3)]
    r = step(coord_client, index=1)
    assert r["ok"] and r["cached"] and r["token"] == toks[1]
    assert r["attempt"]["bytes"] == 0  # 零通信
    assert r["attempt"]["messages"] == []
    # 越序请求报错
    r = coord_client.post("/api/step", json={"index": 9})
    assert r.status_code == 409


# ---------- 重置后按新序列计权 ----------

def test_reset_starts_new_epoch_and_sequence(coord_client):
    configure(coord_client, prompt=PROMPT, seed=SEED, p=0.9, budget=1024)
    st0 = coord_client.get("/api/state").get_json()
    assert step(coord_client)["ok"]
    coord_client.post("/api/reset")
    st1 = coord_client.get("/api/state").get_json()
    assert st1["epoch"] == st0["epoch"] + 1 and st1["confirmed"] == []
    # 新序列第一步重新全量同步提示词
    r = step(coord_client)
    assert r["ok"]
    assert [m["op"] for m in r["attempt"]["messages"]].count("sync") == 2
    exp = reference_sequence(load_param_dicts("uniform"), PROMPT, SEED, 0.9, 1)
    assert r["token"] == exp[0]
    # 重发已确认步仍零通信
    rr = step(coord_client, index=0)
    assert rr["cached"] and rr["attempt"]["bytes"] == 0


# ---------- 换参数组 ----------

@pytest.mark.parametrize("target", ["head90", "boost"])
def test_switch_weight_set(coord_client, target):
    # boost 组档位多、单步翻页较大，给足额度（1 KiB 硬验收只针对 uniform/head90）
    configure(coord_client, prompt=PROMPT, seed=SEED, p=0.9,
              budget=4096 if target == "boost" else 1024)
    assert step(coord_client)["ok"]
    r = coord_client.post("/api/weightset", json={"set": target}).get_json()
    assert r["ok"] and r["state"]["weight_set"] == target
    assert r["state"]["confirmed"] == []  # 换组后序列重置
    exp = reference_sequence(load_param_dicts(target), PROMPT, SEED, 0.9, 3)
    for i in range(3):
        r = step(coord_client)
        assert r["ok"] and r["token"] == exp[i]
