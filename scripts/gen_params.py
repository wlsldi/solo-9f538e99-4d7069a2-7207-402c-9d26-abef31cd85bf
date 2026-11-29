#!/usr/bin/env python3
"""生成两组 4096 词样例的分片参数文件（每组切成两片，各 2048 词）。

- uniform：全表等权（正整数权重 1）。
- head90 ：全表权重互异，头词（词号 0）恰好占总权重的九成。

输出：app/shard/params/{uniform,head90}_{0,1}.json
"""
import json
import os

VOCAB = 4096
HALF = VOCAB // 2
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "app", "shard", "params")


def uniform_table():
    return [1] * VOCAB


def head90_table():
    total = 1_000_000_000
    head = 900_000_000            # 头词占九成
    rest_target = total - head    # 其余 4095 词合计 100_000_000，且权重互异
    # w_i = 20324 + 2*i (i = 1..4095)：互异的正整数，合计 99_999_900；
    # 差额补到末词上，仍保持互异。
    ws = [head] + [20324 + 2 * i for i in range(1, VOCAB)]
    ws[-1] += rest_target - sum(ws[1:])
    assert sum(ws) == total, sum(ws)
    assert len(set(ws)) == VOCAB, "权重必须互异"
    assert ws[0] * 10 == total * 9, "头词必须占九成"
    assert all(isinstance(x, int) and x > 0 for x in ws), "权重必须为正整数"
    return ws


def write_set(name, table):
    for idx in range(2):
        start, end = idx * HALF, (idx + 1) * HALF
        data = {
            "set": name,
            "vocab": VOCAB,
            "start": start,
            "end": end,
            "kind": "table",
            "prefix_boost": 0,
            "weights": table[start:end],
        }
        path = os.path.join(OUT_DIR, f"{name}_{idx}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        print("wrote", path, f"([{start},{end}) sum={sum(table[start:end])})")


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    write_set("uniform", uniform_table())
    write_set("head90", head90_table())
