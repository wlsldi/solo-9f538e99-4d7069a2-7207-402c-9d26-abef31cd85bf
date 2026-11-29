"""分布式 top-p 采样器（协调端）。

采样端只通过进程间消息获取权重信息，不读取分片参数文件。单步协议：

  1) 向两个分片分页拉取去重后的 [权重, 个数] 条目（权重降序），
     直到能确定全局 top-p 截断权重 w*：已合并条目累计权重首次达到
     总权重的 p 倍，且每个分片未取回的条目权重都 < w*（保证 w* 及以上
     的条目已取全，同权重词号升序的名额才能精确分配）。
  2) 计算保留权重总和 S，用会话 RNG 在 [0, S) 的累计权重空间里抽一个
     位置 x，并据已合并的权重条目把 x 换算成（权重档 w_x, 档内词号名次 j）。
  3) 让持有该名次的分片在本地作答词号（pick），不暴露整段权重表。

排序规则：权重降序、同权重按词号升序；取累计权重首次达到总权重 p 倍的
前缀，再按保留权重抽样。与同种子下的整表抽样一致。

每次尝试统计实际收发的消息正文字节数：发送前先核额、读取响应正文前
先核额，任何失败都不会超额。
"""
from __future__ import annotations

import json

import requests


class AttemptError(Exception):
    """单次采样尝试失败；携带已计字节数与消息明细，便于展示。"""

    def __init__(self, kind, detail, meter):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
        self.detail = detail
        self.meter = meter


class ByteMeter:
    """单次尝试的通信计量器：used 永不超过 budget。"""

    def __init__(self, budget: int):
        self.budget = int(budget)
        self.used = 0
        self.messages = []  # [{shard, op, req, resp}]

    def charge_send(self, n: int, shard: str, op: str):
        if self.used + n > self.budget:
            raise AttemptError(
                "budget_exceeded",
                f"发送 {op}->{shard} 需 {n}B，剩余额度 {self.budget - self.used}B", self)
        self.used += n
        self.messages.append({"shard": shard, "op": op, "req": n, "resp": 0})

    def charge_recv(self, n: int, shard: str, op: str):
        if self.used + n > self.budget:
            raise AttemptError(
                "budget_exceeded",
                f"接收 {shard} 的 {op} 响应需 {n}B，剩余额度 {self.budget - self.used}B", self)
        self.used += n
        self.messages[-1]["resp"] = n


class ShardClient:
    def __init__(self, name: str, base_url: str, timeout=(1.0, 3.0)):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def call(self, meter: ByteMeter, op: str, payload: dict) -> dict:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        meter.charge_send(len(body), self.name, op)
        try:
            resp = requests.post(
                f"{self.base_url}/api/{op}", data=body,
                headers={"Content-Type": "application/json",
                         "Accept-Encoding": "identity"},
                stream=True, timeout=self.timeout)
        except requests.RequestException as exc:
            raise AttemptError("shard_unavailable", f"分片{self.name}不可达: {exc}", meter)
        try:
            cl = resp.headers.get("Content-Length")
            if cl is not None:
                size = int(cl)
                if meter.used + size > meter.budget:
                    raise AttemptError(
                        "budget_exceeded",
                        f"分片{self.name}的{op}响应{size}B，剩余额度{meter.budget - meter.used}B",
                        meter)
                content = resp.content
            else:  # 无 Content-Length：限量读取，绝不超过剩余额度
                content = resp.raw.read(meter.budget - meter.used + 1)
                if len(content) > meter.budget - meter.used:
                    raise AttemptError(
                        "budget_exceeded",
                        f"分片{self.name}的{op}响应超出剩余额度", meter)
        finally:
            resp.close()
        meter.charge_recv(len(content), self.name, op)
        if resp.status_code == 503:
            raise AttemptError("shard_unavailable", f"分片{self.name}已挂起(503)", meter)
        if resp.status_code != 200:
            raise AttemptError(
                "shard_error",
                f"分片{self.name}: HTTP {resp.status_code} {content[:200]!r}", meter)
        try:
            return json.loads(content)
        except ValueError:
            raise AttemptError("shard_error", f"分片{self.name}: 响应不是JSON", meter)


class _ShardView:
    """一个分片已取回的权重条目（按权重去重）。"""

    def __init__(self):
        self.start = None
        self.end = None
        self.total = 0
        self.entries = {}  # 权重 -> 个数
        self.next = None   # 下一条未取权重；0 表示已全部取完

    @property
    def min_fetched(self):
        return min(self.entries) if self.entries else None


def _fetch_page(client: ShardClient, view: _ShardView, meter, prefix, limit):
    payload = {"prefix": list(prefix), "limit": int(limit)}
    if view.entries:
        payload["maxw"] = view.min_fetched
    data = client.call(meter, "top", payload)
    view.start, view.end, view.total = data["start"], data["end"], data["total"]
    for w, c in data["entries"]:
        view.entries[int(w)] = view.entries.get(int(w), 0) + int(c)
    view.next = int(data["next"])


def distributed_step(clients, prefix, p, budget, rng):
    """执行一步分布式 top-p 采样。

    返回 (token, meter)。失败抛 AttemptError，并先把 rng 恢复到进入时
    的状态，保证已确认词号与抽样进度照旧。
    """
    meter = ByteMeter(budget)
    rng_state = rng.bit_generator.state
    try:
        views = [_ShardView() for _ in clients]
        limit = 1  # 首页只取 1 条：等权/头词九成两组样例一页即可定界
        for client, view in zip(clients, views):
            _fetch_page(client, view, meter, prefix, limit)

        merged = None
        target = None
        w_star = None
        for _ in range(64):  # 分页轮数上限，防御死循环
            total = sum(v.total for v in views)
            target = p * total
            merged = {}
            for v in views:
                for w, c in v.entries.items():
                    merged[w] = merged.get(w, 0) + c
            cum = 0
            w_star = None
            for w in sorted(merged, reverse=True):
                cum += w * merged[w]
                if cum >= target:  # 累计权重首次达到总权重的 p 倍
                    w_star = w
                    break
            if w_star is not None and all(
                    v.next == 0 or v.next < w_star for v in views):
                break  # w* 及以上的条目已取全
            progressed = False
            for client, view in zip(clients, views):
                if view.next and (w_star is None or view.next >= w_star):
                    limit = min(max(limit * 4, 2), 4096)
                    _fetch_page(client, view, meter, prefix, limit)
                    progressed = True
            if not progressed:
                raise AttemptError(
                    "protocol_error", "无法确定 top-p 截断（分片数据不完整）", meter)
        else:
            raise AttemptError("protocol_error", "分页轮数超限", meter)

        # 截断权重 w* 处应保留的同权重词个数 k（同权按词号升序取前 k 个）
        s_gt = sum(w * c for w, c in merged.items() if w > w_star)
        k = max(1, int((target - s_gt) // w_star))
        while s_gt + k * w_star < target:
            k += 1
        while k > 1 and s_gt + (k - 1) * w_star >= target:
            k -= 1

        # 同权重按词号升序：分片按 start 排序，依次占用 w* 档的保留名额
        order = sorted(range(len(views)), key=lambda i: views[i].start)
        k_rem = k
        ks = [0] * len(views)
        for i in order:
            take = min(k_rem, views[i].entries.get(w_star, 0))
            ks[i] = take
            k_rem -= take
        if k_rem != 0:
            raise AttemptError("protocol_error", "保留名额分配不一致", meter)
        s_retained = s_gt + k * w_star

        # 在 [0, S) 累计权重空间里抽位置 x（每次确认只消耗一个随机数）
        x = int(rng.random() * s_retained)
        # 把 x 换算成（权重档 w_x, 档内词号名次 j）：全局保留序列按
        # （权重降序、同权词号升序）排列，逐档扣减定位
        rest = x
        w_x = j = None
        for w in sorted((w for w in merged if w > w_star), reverse=True):
            width = w * merged[w]
            if rest < width:
                w_x, j = w, rest // w
                break
            rest -= width
        if w_x is None:  # 落在 w* 档（只保留前 k 个）
            w_x, j = w_star, rest // w_star
        # 该档在各分片的保留个数，按词号升序（分片 start 序）找到持有名次的分片
        for i in order:
            cnt_i = ks[i] if w_x == w_star else views[i].entries.get(w_x, 0)
            if j < cnt_i:
                data = clients[i].call(
                    meter, "pick",
                    {"prefix": list(prefix), "w": w_x, "rank": int(j)})
                return int(data["token"]), meter
            j -= cnt_i
        raise AttemptError("protocol_error", "采样名次越界", meter)
    except Exception:
        rng.bit_generator.state = rng_state  # 任何失败都保证抽样进度照旧
        raise
