"""分片进程（Flask）。

两个本地进程各加载一份可替换的分片参数，按已确认前缀计算一段连续词号
的正整数权重，并通过消息向采样端提供：

  GET  /health                 状态（挂起标志、参数来源、词号区间）
  POST /api/top                {prefix, limit, maxw?} ->
                               {start, end, total, entries:[[w,c],...], next}
  POST /api/pick               {prefix, w, rank} -> {token, weight}
  POST /admin/suspend          模拟分片停止：/api/* 一律 503，管理端点仍可用
  POST /admin/resume           恢复
  POST /admin/load             {set?|path?} 热替换分片参数

启动环境变量：PARAM_DIR（参数目录）、SHARD_INDEX（0/1）、WEIGHT_SET、PORT。
"""
import os
import threading

from flask import Flask, jsonify, request

from weights import ParamsError, ShardParams

DEFAULT_PARAM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "params")


def create_app(param_dir=DEFAULT_PARAM_DIR, shard_index=0, weight_set="uniform"):
    app = Flask(__name__)
    app.json.compact = True  # 响应正文紧凑，节省通信额度
    state = {
        "params": None,
        "suspended": False,
        "param_dir": param_dir,
        "shard_index": int(shard_index),
        "lock": threading.Lock(),
    }

    def load_params(set_name=None, path=None):
        if path is None:
            path = os.path.join(
                state["param_dir"], f"{set_name}_{state['shard_index']}.json")
        params = ShardParams.load(path)
        with state["lock"]:
            state["params"] = params
        return params

    load_params(set_name=weight_set)

    def info():
        p = state["params"]
        return {
            "ok": True,
            "suspended": state["suspended"],
            "set": p.set_name,
            "source": p.source,
            "shard_index": state["shard_index"],
            "start": p.start,
            "end": p.end,
            "vocab": p.vocab,
        }

    def check_prefix(raw):
        if not isinstance(raw, list):
            raise ParamsError("prefix 必须是词号数组")
        vocab = state["params"].vocab
        out = []
        for t in raw:
            if isinstance(t, bool):
                raise ParamsError("词号必须为整数")
            t = int(t)
            if not (0 <= t < vocab):
                raise ParamsError(f"词号 {t} 超出词表 [0,{vocab})")
            out.append(t)
        return out

    @app.before_request
    def block_when_suspended():
        if state["suspended"] and request.path.startswith("/api/"):
            return jsonify({"error": "suspended"}), 503

    @app.get("/health")
    def health():
        return jsonify(info())

    @app.post("/api/top")
    def api_top():
        body = request.get_json(force=True, silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "请求体必须是 JSON 对象"}), 400
        try:
            prefix = check_prefix(body.get("prefix", []))
            limit = int(body.get("limit", 1))
            maxw = body.get("maxw")
            maxw = None if maxw is None else int(maxw)
            p = state["params"]
            total, entries, next_w = p.top_entries(prefix, limit, maxw)
            return jsonify({"start": p.start, "end": p.end, "total": total,
                            "entries": entries, "next": next_w})
        except (ParamsError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/pick")
    def api_pick():
        body = request.get_json(force=True, silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "请求体必须是 JSON 对象"}), 400
        try:
            prefix = check_prefix(body.get("prefix", []))
            w_star = int(body["w"])
            rank = int(body["rank"])
            token, weight = state["params"].pick(prefix, w_star, rank)
            return jsonify({"token": token, "weight": weight})
        except (KeyError, ParamsError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/admin/suspend")
    def suspend():
        state["suspended"] = True
        return jsonify(info())

    @app.post("/admin/resume")
    def resume():
        state["suspended"] = False
        return jsonify(info())

    @app.post("/admin/load")
    def load():
        body = request.get_json(force=True, silent=True) or {}
        try:
            load_params(set_name=body.get("set"), path=body.get("path"))
            return jsonify(info())
        except (ParamsError, OSError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400

    return app


if __name__ == "__main__":
    app = create_app(
        param_dir=os.environ.get("PARAM_DIR", DEFAULT_PARAM_DIR),
        shard_index=int(os.environ.get("SHARD_INDEX", "0")),
        weight_set=os.environ.get("WEIGHT_SET", "uniform"),
    )
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")))
