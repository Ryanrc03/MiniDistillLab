"""使用两次真实 pilot 的训练步与验证时间，估算不同实验包所需的单卡时间。"""

import argparse
import json
from pathlib import Path

from suite import STUDENTS, grid
from task import signature


def estimate(root, t):
    cost = {}
    for b in STUDENTS:
        p = root / f"pilot_{t}_{b}_256_hard_11" / "metrics.json"
        m = json.loads(p.read_text())
        assert m["sha"] == signature() and not m["smoke"] and m["actual_steps"] == 8
        extra = m["total_seconds"] - m["train_seconds"]
        cost[b] = 64 * m["step_median_s"] + extra
        print(
            b,
            "estimated minutes per run",
            round(cost[b] / 60, 2),
            "peak reserved GiB",
            m.get("peak_reserved_GiB"),
        )
    for stage in ["lean", "core", "repeat", "dense"]:
        jobs = grid(stage, t)
        hours = sum(cost[b] for _, b, _, _, _ in jobs) / 3600
        print(
            stage,
            len(jobs),
            "runs, %.2f h + 30%% buffer = %.2f h" % (hours, 1.3 * hours),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--primary", choices=["t4", "t8"], default="t8")
    a = p.parse_args()
    estimate(a.root, a.primary)
