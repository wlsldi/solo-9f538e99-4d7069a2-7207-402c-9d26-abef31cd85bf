"""分布式 top-p 采样器（协调端）。

采样端只通过进程间消息获取权重信息，不读取分片参数文件，也**不再每步重发
整段前缀**。前缀同步协议：

  - 新序列（新 epoch）首次出词前，向每片发一条 full 同步，携带整段提示词；
  - 此后每片每步至多一条 incr 同步，只带一个新词号与其位置，绝不重发旧前缀；
  - 同步消息与 top/pick 一样按实际正文字节计入本步通信额度；
  - 同位置重放（上一条 incr 发出后断线、本步重试）在分片端是幂等 no-op，
    不会对同一位置的词号重复加权。

单步 top-p 协议（与整表抽样一致）：

  1) 向两个分片分页拉取去重后的 [权重, 个数] 条目（权重降序），
     直到能确定全局 top-p 截断权重 w*：已合并条目累计权重首次达到
     总权重的 p 倍，且每个分片未取回的条目权重都 < w*。
  2) 计算保留权重总和 S，用会话 RNG 在 [0, S) 累计权重空间抽位置 x，
     并据已合并的权重条目把 x 换算成（权重档 w_x, 档内词号名次 j）。
  3) 让持有该名次的分片在本地作答词号（pick），不暴露整段权重表。

top/pick 请求只携带 (epoch, prefix_len) 做核对，分片始终基于同一份已确认的
落盘前缀算权重——同一步的“查权重档”和“取词”因此天然基于同一前缀。

每次尝试统计实际收发的消息正文字节数：发送前先核额、读取响应正文前
先核额，任何失败都不会超额，且失败先回滚 RNG，抽样进度照旧。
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
        if resp.status_code == 409:
            raise AttemptError("prefix_conflict",
                               f"分片{self.name}拒绝(409) {content[:200]!r}", meter)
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


def _fetch_page(client: ShardClient, view: _ShardView, meter, epoch, prefix_len, limit):
    payload = {"epoch": int(epoch), "length": int(prefix_len), "limit": int(limit)}
    if view.entries:
        payload["maxw"] = view.min_fetched
    data = client.call(meter, "top", payload)
    _check_prefix(data, epoch, prefix_len, client.name, meter)
    view.start, view.end, view.total = data["start"], data["end"], data["total"]
    for w, c in data["entries"]:
        view.entries[int(w)] = view.entries.get(int(w), 0) + int(c)
    view.next = int(data["next"])


def _check_prefix(data, epoch, prefix_len, shard_name, meter):
    """核对分片确实在同一 epoch、同一已确认前缀上作答。"""
    if int(data.get("epoch", -1)) != epoch or int(data.get("prefix_len", -1)) != prefix_len:
        raise AttemptError(
            "prefix_mismatch",
            f"分片{shard_name}前缀不符：应答 epoch={data.get('epoch')} "
            f"len={data.get('prefix_len')}，需要 epoch={epoch} len={prefix_len}",
            meter)


def _sync_prefix(clients, watermarks, meter, epoch, full_prefix, prompt_len):
    """把每片的已同步前缀推进到当前完整前缀长度 target_len。

    严格遵守同步纪律：
      - 新 epoch 的第一步（target_len == 提示词长度）：full 同步，一次性
        发提示词，这是唯一允许发送多词前缀的场合；
      - 此后每片每步至多一条 incr 同步，只发 (pos, token) 一个新词号，
        绝不重发任何旧前缀；
      - watermark 显示该片已在目标前缀上（含重启后从落盘恢复）：零通信。
    同 epoch 下若差距超过一个词号（落盘状态丢失等），报 prefix_gap 失败，
    保留原序列与随机进度，绝不逐词重读历史。
    """
    target_len = len(full_prefix)
    for client in clients:
        wm = watermarks[client]
        if wm is not None and wm["epoch"] == epoch and wm["prefix_len"] == target_len:
            continue  # 本片已在同一已确认前缀上，无需任何同步消息
        new_epoch = wm is None or wm["epoch"] != epoch
        if new_epoch:
            if target_len != prompt_len:
                # 理论上不会发生：epoch 每次重置都从提示词长度重新起步
                raise AttemptError(
                    "prefix_gap",
                    f"分片{client.name}处于旧 epoch 而本步已含确认词，拒绝重发旧前缀",
                    meter)
            data = client.call(meter, "sync",
                               {"mode": "full", "epoch": int(epoch),
                                "prefix": list(full_prefix)})
        elif target_len - wm["prefix_len"] == 1:
            # 同 epoch 且恰好差一个词号：只同步这一个新词号，不带任何旧前缀
            pos = target_len - 1
            data = client.call(meter, "sync",
                               {"mode": "incr", "epoch": int(epoch),
                                "pos": int(pos), "token": int(full_prefix[pos])})
        else:
            # 同 epoch 但差距不是“恰好一个新词号”（落后 >1、超前或为 0 之外的
            # 异常，如重启丢落盘状态）：本地直接判失败，不发任何消息，
            # 绝不逐词重读历史
            raise AttemptError(
                "prefix_gap",
                f"分片{client.name}前缀缺口：本片 len={wm['prefix_len']}，"
                f"需要 len={target_len}；拒绝逐词重读历史", meter)
        if not data.get("ok"):
            raise AttemptError("shard_error",
                               f"分片{client.name}同步被拒: {data}", meter)
        watermarks[client] = {"epoch": int(data["epoch"]),
                              "prefix_len": int(data["prefix_len"])}
        wm = watermarks[client]
        if wm["epoch"] != epoch or wm["prefix_len"] != target_len:
            raise AttemptError(
                "prefix_mismatch",
                f"分片{client.name}同步后仍为 epoch={wm['epoch']} "
                f"len={wm['prefix_len']}，需要 epoch={epoch} len={target_len}",
                meter)


def distributed_step(clients, full_prefix, prompt_len, p, budget, rng,
                     epoch, watermarks):
    """执行一步分布式 top-p 采样。

    full_prefix：提示词 + 已确认词号（本步采样所依据的完整已确认前缀）。
    返回 (token, meter)。失败抛 AttemptError，并先把 rng 恢复到进入时的
    状态，保证已确认词号与抽样进度照旧；watermarks 仅在同步成功时推进。
    """
    meter = ByteMeter(budget)
    rng_state = rng.bit_generator.state
    target_len = len(full_prefix)
    try:
        _sync_prefix(clients, watermarks, meter, epoch, full_prefix, prompt_len)

        views = [_ShardView() for _ in clients]
        limit = 1  # 首页只取 1 条：等权/头词九成两组样例一页即可定界
        for client, view in zip(clients, views):
            _fetch_page(client, view, meter, epoch, target_len, limit)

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
                    _fetch_page(client, view, meter, epoch, target_len, limit)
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
                    {"epoch": int(epoch), "length": int(target_len),
                     "w": w_x, "rank": int(j)})
                _check_prefix(data, epoch, target_len, clients[i].name, meter)
                return int(data["token"]), meter
            j -= cnt_i
        raise AttemptError("protocol_error", "采样名次越界", meter)
    except Exception:
        rng.bit_generator.state = rng_state  # 任何失败都保证抽样进度照旧
        raise
