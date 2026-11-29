"""整表参照采样器：在同一进程内对合并后的完整权重表做 top-p 抽样。

用于校验分布式采样序列与同种子整表抽样一致。排序与截断规则与协调端
完全相同：权重降序、同权按词号升序，取累计权重首次达到总权重 p 倍的
前缀，再按保留权重抽样；每步恰好消耗一个随机数。
"""
import bisect

import numpy as np


def full_weights(param_dicts, prefix):
    """按已确认前缀计算整表正整数权重（与分片端同一规则）。"""
    vocab = param_dicts[0]["vocab"]
    w = np.zeros(vocab, dtype=np.int64)
    for pd in param_dicts:
        w[pd["start"]:pd["end"]] = np.asarray(pd["weights"], dtype=np.int64)
    boost = int(param_dicts[0].get("prefix_boost", 0))
    if boost and prefix:
        for tok in prefix:
            w[int(tok)] += boost
    return w


def reference_sequence(param_dicts, prompt, seed, p, steps):
    """整表 top-p 抽样，返回 steps 个词号。"""
    rng = np.random.default_rng(seed)
    seq = []
    for _ in range(steps):
        prefix = list(prompt) + seq
        w = full_weights(param_dicts, prefix)
        ids = np.arange(w.size)
        order = np.lexsort((ids, -w))  # 权重降序，同权词号升序
        cum = np.cumsum(w[order]).tolist()
        target = p * cum[-1]
        cut = bisect.bisect_left(cum, target)  # 累计首次达到 p 倍总权重
        total_retained = cum[cut]
        x = int(rng.random() * total_retained)  # 累计权重空间 [0, S) 中的位置
        idx = bisect.bisect_right(cum, x)       # 位置落在哪个词的权重区间
        seq.append(int(ids[order[idx]]))
    return seq
