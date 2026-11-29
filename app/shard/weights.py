"""分片权重计算。

每个分片进程加载一份可替换的分片参数（JSON），据此按已确认前缀计算
一段连续词号 [start, end) 的正整数权重。参数格式：

{
  "set": "uniform",          # 参数集名
  "vocab": 4096,             # 全表词数
  "start": 0, "end": 2048,   # 本分片负责的连续词号区间
  "kind": "table",           # 权重来源：查表
  "prefix_boost": 0,         # 可选：前缀中每出现一次该词，权重加此值
  "weights": [ ... ]         # 区间基础权重，长度 end-start，正整数
}
"""
from __future__ import annotations

import json

import numpy as np


class ParamsError(ValueError):
    """分片参数或请求参数非法。"""


class ShardParams:
    """一份分片参数：连续词号区间的基础权重表 + 可选前缀增益。"""

    def __init__(self, data: dict, source: str = "<dict>"):
        try:
            self.set_name = str(data["set"])
            self.vocab = int(data["vocab"])
            self.start = int(data["start"])
            self.end = int(data["end"])
            self.kind = str(data.get("kind", "table"))
            self.prefix_boost = int(data.get("prefix_boost", 0))
            weights = data["weights"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ParamsError(f"{source}: 参数缺字段或类型错误: {exc}") from exc
        if self.kind != "table":
            raise ParamsError(f"{source}: 未知 kind={self.kind!r}")
        if not (0 <= self.start < self.end <= self.vocab):
            raise ParamsError(
                f"{source}: 非法区间 [{self.start}, {self.end}) / vocab={self.vocab}")
        if not isinstance(weights, list) or len(weights) != self.end - self.start:
            raise ParamsError(f"{source}: 权重表长度须等于区间长度 {self.end - self.start}")
        if not all(isinstance(x, int) and not isinstance(x, bool) for x in weights):
            raise ParamsError(f"{source}: 权重必须为整数")
        base = np.asarray(weights, dtype=np.int64)
        if int(base.min()) <= 0:
            raise ParamsError(f"{source}: 权重必须为正整数")
        if self.prefix_boost < 0:
            raise ParamsError(f"{source}: prefix_boost 必须 >= 0")
        self.base = base
        self.source = source

    @classmethod
    def load(cls, path: str) -> "ShardParams":
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f), source=path)

    def weights_for(self, prefix) -> np.ndarray:
        """按已确认前缀计算本分片连续词号区间的正整数权重。"""
        w = self.base.copy()
        if self.prefix_boost and prefix:
            for tok in prefix:
                if self.start <= tok < self.end:
                    w[tok - self.start] += self.prefix_boost
        return w

    def top_entries(self, prefix, limit: int, maxw=None):
        """返回 (总权重, 去重条目, 下一条目权重)。

        条目为 [权重, 个数]，按权重降序；至多 limit 条；若给 maxw 则只取
        权重 < maxw 的条目（用于分页）。next 为未返回条目中的最大权重，
        0 表示已全部取完。
        """
        if limit < 1:
            raise ParamsError("limit 必须 >= 1")
        w = self.weights_for(prefix)
        vals, counts = np.unique(w, return_counts=True)  # vals 升序
        if maxw is not None:
            keep = vals < int(maxw)
            vals, counts = vals[keep], counts[keep]
        vals = vals[::-1]
        counts = counts[::-1]
        entries = [[int(v), int(c)] for v, c in zip(vals[:limit], counts[:limit])]
        next_w = int(vals[limit]) if vals.size > limit else 0
        return int(w.sum()), entries, next_w

    def pick(self, prefix, w_star: int, rank: int):
        """返回本分片内权重 == w_star 的词中，词号升序第 rank 个（0 起）。

        协调端已把全局采样位置换算成（权重档, 档内词号名次），分片只需
        在本地作答，不暴露整段权重表。
        """
        w = self.weights_for(prefix)
        ids = np.arange(self.start, self.end)
        eq_ids = ids[w == w_star]  # ids 本身升序
        if not (0 <= rank < eq_ids.size):
            raise ParamsError(
                f"rank={rank} 超出本片权重=={w_star} 的个数 {eq_ids.size}")
        tok = int(eq_ids[rank])
        return tok, int(w_star)
