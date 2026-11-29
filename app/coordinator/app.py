"""协调端演练页（Flask）。

网页可填：至多 16 个提示词号、随机种子、top-p、单次尝试的通信额度、
续写步数；逐词或批量续写；停/启任一分片；切换词表参数组。

会话状态：已确认词号 + 抽样进度（RNG）+ 序列纪元 epoch + 每分片同步水位。
前缀同步纪律：新 epoch 首次只全量同步提示词，此后每片每步至多增量同步一个
新词号，不重发旧前缀；同步消息计入单步额度。限额不足、前缀冲突或分片中断
时，已确认词号与抽样进度照旧；重发已确认的一步直接返回原词号（零通信）。
"""
import collections
import os
import threading
import time

import numpy as np
import requests
from flask import Flask, jsonify, render_template, request

from sampler import AttemptError, ShardClient, distributed_step

MAX_PROMPT = 16
DEFAULT_VOCAB = 4096
WEIGHT_SETS = ["uniform", "head90", "boost"]


def create_app(shard_a_url=None, shard_b_url=None):
    app = Flask(__name__)
    app.json.compact = True
    clients = [
        ShardClient("A", shard_a_url
                    or os.environ.get("SHARD_A_URL", "http://127.0.0.1:5001")),
        ShardClient("B", shard_b_url
                    or os.environ.get("SHARD_B_URL", "http://127.0.0.1:5002")),
    ]

    lock = threading.Lock()
    # epoch 起点带时间戳：即使协调端自身重启，也不会与分片落盘的旧 epoch 撞号
    session = {
        "prompt": [],
        "seed": 1234,
        "p": 0.9,
        "budget": 1024,
        "confirmed": [],
        "rng": np.random.default_rng(1234),
        "epoch": int(time.time() * 1000),
        "watermarks": {c: None for c in clients},  # 每分片 {epoch, prefix_len}
        "attempts": collections.deque(maxlen=200),
    }

    def reset_sequence():
        # 新序列：纪元 +1 并清空各片同步水位；分片收到新 epoch 的 full 同步后
        # 整体替换落盘前缀，按新序列计权
        session["epoch"] += 1
        session["confirmed"] = []
        session["rng"] = np.random.default_rng(session["seed"])
        session["watermarks"] = {c: None for c in clients}

    def shard_health(client):
        try:
            r = requests.get(client.base_url + "/health", timeout=1.0)
            return r.json()
        except requests.RequestException as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def state_view():
        healths = [shard_health(c) for c in clients]
        weight_set = None
        if all(h.get("ok") for h in healths) and len({h["set"] for h in healths}) == 1:
            weight_set = healths[0]["set"]
        return {
            "config": {
                "prompt": session["prompt"],
                "seed": session["seed"],
                "p": session["p"],
                "budget": session["budget"],
                "max_prompt": MAX_PROMPT,
                "weight_sets": WEIGHT_SETS,
            },
            "weight_set": weight_set,
            "epoch": session["epoch"],
            "confirmed": session["confirmed"],
            "attempts": list(session["attempts"])[-50:],
            "shards": [dict(h, name=c.name) for h, c in zip(healths, clients)],
        }

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/state")
    def api_state():
        return jsonify(state_view())

    @app.post("/api/config")
    def api_config():
        body = request.get_json(force=True, silent=True) or {}
        with lock:
            try:
                new_prompt = session["prompt"]
                if "prompt" in body:
                    raw = body["prompt"]
                    if isinstance(raw, str):
                        raw = [t for t in raw.replace(",", " ").split() if t]
                    if not isinstance(raw, list) or len(raw) > MAX_PROMPT:
                        raise ValueError(f"提示词号至多 {MAX_PROMPT} 个")
                    vocab = DEFAULT_VOCAB
                    healths = [shard_health(c) for c in clients]
                    if all(h.get("ok") for h in healths):
                        vocab = max(h["vocab"] for h in healths)
                    new_prompt = []
                    for t in raw:
                        t = int(t)
                        if not (0 <= t < vocab):
                            raise ValueError(f"词号 {t} 超出词表 [0,{vocab})")
                        new_prompt.append(t)
                new_seed = int(body.get("seed", session["seed"]))
                if not (0 <= new_seed < 2 ** 63):
                    raise ValueError("seed 超出范围")
                new_p = float(body.get("p", session["p"]))
                if not (0.0 < new_p <= 1.0):
                    raise ValueError("top-p 须在 (0,1] 内")
                new_budget = int(body.get("budget", session["budget"]))
                if new_budget < 1:
                    raise ValueError("通信额度必须为正整数")
            except (TypeError, ValueError) as exc:
                return jsonify({"ok": False, "error": str(exc)}), 400
            # 提示词/种子/top-p 变化会重置已确认序列与抽样进度（新 epoch）；
            # 只调额度不影响序列，也不触发任何同步
            if (new_prompt != session["prompt"] or new_seed != session["seed"]
                    or new_p != session["p"]):
                session["prompt"] = new_prompt
                session["seed"] = new_seed
                session["p"] = new_p
                reset_sequence()
            session["budget"] = new_budget
            return jsonify({"ok": True, "state": state_view()})

    @app.post("/api/reset")
    def api_reset():
        with lock:
            reset_sequence()
            return jsonify({"ok": True, "state": state_view()})

    @app.post("/api/step")
    def api_step():
        body = request.get_json(force=True, silent=True) or {}
        with lock:
            n = len(session["confirmed"])
            try:
                index = int(body.get("index", n))
            except (TypeError, ValueError):
                return jsonify({"ok": False,
                                "error": {"kind": "bad_index", "detail": "index 必须是整数"}}), 400
            if index < 0 or index > n:
                return jsonify({"ok": False, "error": {
                    "kind": "bad_index",
                    "detail": f"只能逐步确认：当前已确认 {n} 步，请求第 {index} 步"}}), 409
            if index < n:  # 重发已确认的一步：返回原词号，零通信、零同步
                token = session["confirmed"][index]
                rec = {"step": index, "ok": True, "cached": True, "token": token,
                       "bytes": 0, "budget": session["budget"], "messages": [],
                       "error": None}
                session["attempts"].append(rec)
                return jsonify({"ok": True, "cached": True, "token": token, "attempt": rec})
            prefix = session["prompt"] + session["confirmed"]
            try:
                token, meter = distributed_step(
                    clients, prefix, len(session["prompt"]),
                    session["p"], session["budget"], session["rng"],
                    session["epoch"], session["watermarks"])
            except AttemptError as exc:
                rec = {"step": index, "ok": False, "cached": False, "token": None,
                       "bytes": exc.meter.used, "budget": exc.meter.budget,
                       "messages": exc.meter.messages,
                       "error": {"kind": exc.kind, "detail": exc.detail}}
                session["attempts"].append(rec)
                return jsonify({"ok": False, "attempt": rec})
            session["confirmed"].append(token)
            # 同步水位由 sampler 在每条 sync 成功后按分片应答推进，这里不覆盖
            rec = {"step": index, "ok": True, "cached": False, "token": token,
                   "bytes": meter.used, "budget": meter.budget,
                   "messages": meter.messages, "error": None}
            session["attempts"].append(rec)
            return jsonify({"ok": True, "cached": False, "token": token, "attempt": rec})

    @app.post("/api/shard/<name>/<action>")
    def api_shard(name, action):
        if action not in ("suspend", "resume"):
            return jsonify({"ok": False, "error": "未知操作"}), 400
        client = next((c for c in clients if c.name == name.upper()), None)
        if client is None:
            return jsonify({"ok": False, "error": "未知分片"}), 404
        try:
            r = requests.post(f"{client.base_url}/admin/{action}", timeout=2.0)
            return jsonify({"ok": r.status_code == 200, "shard": r.json()})
        except requests.RequestException as exc:
            return jsonify({"ok": False, "error": str(exc)}), 502

    @app.post("/api/weightset")
    def api_weightset():
        body = request.get_json(force=True, silent=True) or {}
        name = str(body.get("set", ""))
        if name not in WEIGHT_SETS:
            return jsonify({"ok": False,
                            "error": f"未知参数组 {name!r}，可选 {WEIGHT_SETS}"}), 400
        results = []
        for c in clients:
            try:
                r = requests.post(f"{c.base_url}/admin/load",
                                  json={"set": name}, timeout=3.0)
                results.append({"shard": c.name, "status": r.status_code,
                                "body": r.json()})
            except requests.RequestException as exc:
                results.append({"shard": c.name, "error": str(exc)})
        if all(r.get("status") == 200 for r in results):
            with lock:
                # 换参数组后序列重置（新 epoch）；分片侧 /admin/load 已清空落盘前缀
                reset_sequence()
            return jsonify({"ok": True, "results": results, "state": state_view()})
        return jsonify({"ok": False, "results": results}), 502

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), threaded=True)
