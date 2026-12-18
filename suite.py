"""不同模型在独立进程里执行。只需标准库生成实验清单，真正执行时才加载 PyTorch。"""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from task import signature

TEACHERS = {"t4": "Qwen/Qwen3-4B", "t8": "Qwen/Qwen3-8B"}
STUDENTS = {"s06": "Qwen/Qwen3-0.6B", "s17": "Qwen/Qwen3-1.7B"}


def grid(stage, t):
    # 每项为教师、学生、训练候选数、目标、seed
    jobs = [(t, "s06", n, k, 11) for n in [256, 64, 1024] for k in ["hard", "soft"]]
    jobs += [(t, "s06", 256, "mix", 11)]
    jobs += [
        (a, b, 256, "hard", 11)
        for a in TEACHERS
        for b in STUDENTS
        if (a, b) != (t, "s06")
    ]
    if stage == "lean":
        return jobs
    jobs += [(t, "s06", n, "mix", 11) for n in [64, 1024]] + [
        (None, "s06", 256, "gold", 11)
    ]
    if stage == "core":
        return jobs
    if stage == "repeat":
        return [
            (t, "s06", 256, k, seed)
            for k in ["hard", "soft", "mix"]
            for seed in [22, 33]
        ]
    if stage == "dense":
        return [
            (t, "s06", n, k, 11) for n in [128, 512] for k in ["hard", "soft", "mix"]
        ]
    raise ValueError(stage)


def summary(root):
    rows = []
    for p in sorted(root.glob("*/metrics.json")):
        m = json.loads(p.read_text())
        which = "test" if "test" in m else "dev"
        row = dict(
            id=p.parent.name,
            split=which,
            acc=m[which]["acc"],
            macro_f1=m[which]["macro_f1"],
        )
        for key in [
            "mode",
            "model",
            "teacher_model",
            "adapter",
            "kind",
            "n",
            "seed",
            "actual_steps",
            "micro",
            "eval_bs",
            "train_seconds",
            "step_median_s",
            "eval_ms_per_example",
            "label_seconds",
            "peak_reserved_GiB",
            "total_seconds",
            "sha",
        ]:
            row[key] = (
                m.get(key, "")
                if m["mode"] == "train" or key not in ["kind", "n", "seed", "micro"]
                else ""
            )
        rows.append(row)
    if rows:
        with (root / "summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        for r in rows:
            print(
                r["id"],
                r["split"],
                "Acc %.2f%% F1 %.2f%%" % (r["acc"] * 100, r["macro_f1"] * 100),
            )


def main(a):
    root = Path(a.root)
    if a.stage == "report":
        return summary(root)

    def launch(name, mode, model, extra):
        out = root / name
        cmd = [
            sys.executable,
            "run.py",
            mode,
            "--model",
            model,
            "--out",
            str(out),
            "--eval-bs",
            str(a.eval_bs),
        ] + extra
        print(" ".join(cmd), flush=True)
        if a.dry:
            return
        if (out / "metrics.json").exists():
            cfg = json.loads((out / "metrics.json").read_text())
            assert (
                cfg["sha"] == signature()
                and cfg["model"] == model
                and cfg["mode"] == mode
                and not cfg["smoke"]
            )
            assert cfg["eval_bs"] == a.eval_bs and cfg["quant"] == ("--quant" in extra)
            if mode == "train":
                for opt in ["micro", "steps", "kind", "n", "seed", "teacher"]:
                    flag = "--" + opt
                    if flag in extra:
                        assert str(cfg[opt]) == extra[extra.index(flag) + 1], (
                            "旧参数不一致，请换 root"
                        )
            print("已完成，跳过", name)
            return
        subprocess.run(cmd, check=True)

    if a.stage in ("prepare", "screen"):
        for key, model in TEACHERS.items():
            launch(
                ("screen_" if a.stage == "screen" else "") + key,
                "dev" if a.stage == "screen" else "cache",
                model,
                ["--quant"],
            )
        for key, model in STUDENTS.items():
            launch(key, "dev", model, [])
    elif a.stage == "final":
        if not a.ids:
            raise ValueError("先用开发集选模型，再用 --ids 指定对照和适配器")
        for name in a.ids:
            if name in TEACHERS:
                launch("test_" + name, "test", TEACHERS[name], ["--quant"])
            elif name in STUDENTS:
                launch("test_" + name, "test", STUDENTS[name], [])
            else:
                info = json.loads((root / name / "metrics.json").read_text())
                assert info["mode"] == "train" and info["actual_steps"] == 64
                launch(
                    "test_" + name,
                    "test",
                    info["model"],
                    ["--adapter", str(root / name)],
                )
    else:
        jobs = (
            grid(a.stage, a.primary)
            if a.stage != "pilot"
            else [(a.primary, b, 256, "hard", 11) for b in STUDENTS]
        )
        for t, b, n, k, seed in jobs:
            prefix = "pilot_" if a.stage == "pilot" else ""
            name = f"{prefix}{t or 'ref'}_{b}_{n}_{k}_{seed}"
            options = [
                "--n",
                str(n),
                "--seed",
                str(seed),
                "--kind",
                k,
                "--steps",
                str(8 if a.stage == "pilot" else 64),
                "--micro",
                str(a.micro),
            ]
            if t:
                options += ["--teacher", str(root / t)]
            launch(name, "train", STUDENTS[b], options)
    if not a.dry:
        summary(root)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage",
        choices=[
            "prepare",
            "screen",
            "pilot",
            "lean",
            "core",
            "repeat",
            "dense",
            "report",
            "final",
        ],
    )
    p.add_argument("--dry", action="store_true")
    p.add_argument("--root", default="runs")
    p.add_argument("--eval-bs", type=int, default=4)
    p.add_argument("--micro", type=int, choices=[1, 2, 4, 8], default=2)
    p.add_argument("--primary", choices=["t4", "t8"], default="t8")
    p.add_argument("--ids", nargs="+")
    main(p.parse_args())
