import importlib.util
import json
import os
import sys
import tempfile
import threading

import pytest

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHARD_DIR = os.path.join(APP_DIR, "shard")
COORD_DIR = os.path.join(APP_DIR, "coordinator")
sys.path.insert(0, SHARD_DIR)
sys.path.insert(0, COORD_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


shard_app_mod = _load_module("shard_app", os.path.join(SHARD_DIR, "app.py"))
coord_app_mod = _load_module("coord_app", os.path.join(COORD_DIR, "app.py"))
weights_mod = _load_module("shard_weights", os.path.join(SHARD_DIR, "weights.py"))
prefix_store_mod = _load_module(
    "prefix_store_mod", os.path.join(SHARD_DIR, "prefix_store.py"))

PARAM_DIR = os.path.join(SHARD_DIR, "params")


def load_param_dicts(set_name):
    """测试代码可直接读参数文件（采样端本身不读，只走消息）。"""
    out = []
    for i in range(2):
        with open(os.path.join(PARAM_DIR, f"{set_name}_{i}.json"),
                  encoding="utf-8") as f:
            out.append(json.load(f))
    return out


class ShardServer:
    """在后台线程里跑一个真实的分片进程（HTTP），前缀落盘到独立临时目录。"""

    def __init__(self, shard_index, weight_set="uniform", state_dir=None):
        from werkzeug.serving import make_server

        self._owned_dir = state_dir is None
        self.state_dir = state_dir or tempfile.mkdtemp(
            prefix=f"shard{shard_index}-")
        app = shard_app_mod.create_app(
            param_dir=PARAM_DIR, shard_index=shard_index,
            weight_set=weight_set, state_dir=self.state_dir)
        self._server = make_server("127.0.0.1", 0, app)
        self.port = self._server.server_port
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self.app = app

    def stop(self):
        self._server.shutdown()
        self._thread.join(timeout=5)


@pytest.fixture
def shard_urls():
    """启动一对分片（默认 uniform），测试结束即停。"""
    servers = []

    def spawn(weight_set="uniform", state_dirs=None):
        dirs = state_dirs or (None, None)
        pair = [ShardServer(0, weight_set, dirs[0]),
                ShardServer(1, weight_set, dirs[1])]
        servers.extend(pair)
        return pair[0].url, pair[1].url

    yield spawn
    for s in servers:
        s.stop()


@pytest.fixture
def coord_client(shard_urls):
    """启动一对分片 + 协调端测试客户端。"""
    url_a, url_b = shard_urls("uniform")
    app = coord_app_mod.create_app(url_a, url_b)
    return app.test_client()


def configure(client, **kw):
    r = client.post("/api/config", json=kw)
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["ok"], r.get_json()


def step(client, index=None):
    body = {} if index is None else {"index": index}
    return client.post("/api/step", json=body).get_json()


def confirmed(client):
    return client.get("/api/state").get_json()["confirmed"]
