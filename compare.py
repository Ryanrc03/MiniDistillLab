"""两个已完成的实验目录按相同题目配对，报告 B 减 A 的准确率变化。"""

import argparse
import json
from pathlib import Path

import numpy as np

from task import signature, splits


def compare(a, b):
    configs = [json.loads((p / "metrics.json").read_text()) for p in [a, b]]
    assert all(not r["smoke"] and r["sha"] == signature() for r in configs)
    split = "test" if "test" in configs[0] else "dev"
    assert split in configs[1]
    y = np.array([y for _, y in splits()[split]])
    pa, pb = [np.load(p / (split + ".npy")).argmax(1) for p in [a, b]]
    assert pa.shape == pb.shape == y.shape
    d = (pb == y).astype(float) - (pa == y)
    rng = np.random.default_rng(11)
    # 按类别分层的配对 bootstrap，保持每类占比不变
    means = []
    for k in range(8):
        values = d[y == k]
        means.append(rng.choice(values, size=(5000, len(values)), replace=True).mean(1))
    low, high = np.percentile(np.mean(means, 0), [2.5, 97.5])
    print(
        split,
        "B-A %.2f pp, paired bootstrap 95%% [%.2f, %.2f] pp"
        % (100 * d.mean(), 100 * low, 100 * high),
    )
    print(
        "B wins",
        int((d > 0).sum()),
        "A wins",
        int((d < 0).sum()),
        "same prediction",
        int((pa == pb).sum()),
    )
    print("first changed indices", np.flatnonzero(pa != pb)[:20].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    args = parser.parse_args()
    compare(args.a, args.b)
