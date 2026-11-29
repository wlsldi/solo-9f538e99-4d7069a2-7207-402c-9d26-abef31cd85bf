"""分片进程（Flask）。

两个本地进程各加载一份可替换的分片参数，并在本地落盘保存**协调端已同步的
前缀**。协调端不再每步重发整段前缀：

  GET  /health                 状态（挂起标志、参数来源、词号区间、已同步前缀）
  POST /api/sync               前缀同步（也计入协调端单步通信额度）：
                                 {"mode":"full","epoch":E,"prefix":[...]} 首次全量
                                 {"mode":"incr","epoch":E,"pos":i,"token":t} 每步一词
  POST /api/top                {epoch, length, limit, maxw?} ->
                               {start,end,total,entries:[[w,c],...],next,
                                epoch,prefix_len,hash}
  POST /api/pick               {epoch, length, w, rank} ->
                               {token,weight,epoch,prefix_len,hash}
  POST /admin/suspend          模拟分片停止：/api/* 一律 503，管理端点仍可用
  POST /admin/resume           恢复
  POST /admin/load             {set?|path?} 热替换分片参数（同时清空已同步前缀）

top/pick 只基于本片落盘的已确认前缀算权重；请求里的 epoch/length 仅用于核对，
与落盘状态不符即 409，协调端须先同步再查。重启进程后从状态文件恢复前缀，
无需逐词重读历史。

启动环境变量：PARAM_DIR、STATE_DIR、SHARD_INDEX（0/1）、WEIGHT_SET、PORT。
"""
import os
import threading

from flask import Flask, jsonify, request

from prefix_store import PrefixError, PrefixStore, prefix_hash
from weights import ParamsError, ShardParams

DEFAULT_PARAM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "params")
DEFAULT_STATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "state")


def create_app(param_dir=DEFAULT_PARAM_DIR, shard_index=0, weight_set="uniform",
               state_dir=DEFAULT_STATE_DIR):
    app = Flask(__name__)
    app.json.compact = True  # 响应正文紧凑，节省通信额度
    state = {
        "params": None,
        "suspended": False,
        "param_dir": param_dir,
        "shard_index": int(shard_index),
        "lock": threading.Lock(),
    }
    store = PrefixStore(state_dir)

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
            **store.view(),
        }

    def check_tokens(raw, name):
        if not isinstance(raw, list):
            raise ParamsError(f"{name} 必须是词号数组")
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

    def require_epoch(body):
        """top/pick 的前置核对：epoch 与前缀长度须与落盘状态完全一致。"""
        try:
            epoch = int(body["epoch"])
            length = int(body["length"])
        except (KeyError, TypeError, ValueError):
            raise ParamsError("须提供整数 epoch 与 length")
        store.ensure(epoch, length)  # 不符抛 PrefixError -> 409
        return epoch, length

    @app.before_request
    def block_when_suspended():
        if state["suspended"] and request.path.startswith("/api/"):
            return jsonify({"error": "suspended"}), 503

    @app.get("/health")
    def health():
        return jsonify(info())

    @app.post("/api/sync")
    def api_sync():
        body = request.get_json(force=True, silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "请求体必须是 JSON 对象"}), 400
        try:
            mode = str(body.get("mode", ""))
            epoch = int(body.get("epoch"))
            if mode == "full":
                prefix = check_tokens(body.get("prefix", []), "prefix")
                with state["lock"]:
                    ep, plen, h = store.sync("full", epoch, prefix=prefix)
            elif mode == "incr":
                token = check_tokens([body.get("token")], "token")[0]
                with state["lock"]:
                    ep, plen, h = store.sync(
                        "incr", epoch, token=token, pos=int(body.get("pos")))
            else:
                return jsonify({"error": "mode 仅支持 full/incr"}), 400
        except PrefixError as exc:
            # 同步缺口/冲突/epoch 不符：409，协调端保留原序列与随机进度后重试
            return jsonify({"error": str(exc), **store.view()}), 409
        except (ParamsError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"ok": True, "mode": mode, "epoch": ep,
                        "prefix_len": plen, "hash": h})

    @app.post("/api/top")
    def api_top():
        body = request.get_json(force=True, silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "请求体必须是 JSON 对象"}), 400
        try:
            require_epoch(body)
            limit = int(body.get("limit", 1))
            maxw = body.get("maxw")
            maxw = None if maxw is None else int(maxw)
            p = state["params"]
            with state["lock"]:
                # 查权重只基于落盘的已确认前缀，请求体不再携带整段前缀
                total, entries, next_w = p.top_entries(store.prefix, limit, maxw)
            return jsonify({"start": p.start, "end": p.end, "total": total,
                            "entries": entries, "next": next_w,
                            "epoch": store.epoch, "prefix_len": len(store.prefix),
                            "hash": prefix_hash(store.prefix)})
        except PrefixError as exc:
            return jsonify({"error": str(exc), **store.view()}), 409
        except (ParamsError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/pick")
    def api_pick():
        body = request.get_json(force=True, silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "请求体必须是 JSON 对象"}), 400
        try:
            require_epoch(body)
            w_star = int(body["w"])
            rank = int(body["rank"])
            p = state["params"]
            with state["lock"]:
                # 与同一步的 top 基于同一已确认前缀（落盘状态在一步内不变）
                token, weight = p.pick(store.prefix, w_star, rank)
            return jsonify({"token": token, "weight": weight,
                            "epoch": store.epoch, "prefix_len": len(store.prefix),
                            "hash": prefix_hash(store.prefix)})
        except PrefixError as exc:
            return jsonify({"error": str(exc), **store.view()}), 409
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
            with state["lock"]:
                store.reset()  # 换参数后旧前缀不再可比，协调端会以新 epoch 全量同步
            return jsonify(info())
        except (ParamsError, OSError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400

    return app


if __name__ == "__main__":
    app = create_app(
        param_dir=os.environ.get("PARAM_DIR", DEFAULT_PARAM_DIR),
        state_dir=os.environ.get("STATE_DIR", DEFAULT_STATE_DIR),
        shard_index=int(os.environ.get("SHARD_INDEX", "0")),
        weight_set=os.environ.get("WEIGHT_SET", "uniform"),
    )
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")))
