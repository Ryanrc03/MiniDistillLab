"""Offline comparison only. Run after both students have finished."""
import json
from pathlib import Path

import numpy as np

from compare import compare
from task import CODES, signature, splits


def read(path):
    return json.loads((path / "metrics.json").read_text())


def main():
    old, new = Path("runs/t8_s06_256_hard_11"), Path("runs_blackbox/bb_hard")
    a, b = read(old), read(new)
    for key in ("sha", "model", "revision", "kind", "n", "actual_steps", "seed",
                "micro", "eval_bs", "teacher_model", "no_checkpoint", "torch"):
        assert a[key] == b[key], key
    assert a["sha"] == signature() and a["n"] == 256
    rows = splits()
    caches = [Path(m["teacher"]) for m in (a,b)]
    assert read(caches[0])["revision"] == read(caches[1])["revision"]
    answers = [np.load(p / "answers.npy")[:256] for p in caches]
    raw = (caches[1] / "greedy.jsonl").read_text().splitlines()
    assert len(raw) == 256
    for i, line in enumerate(raw):
        r = json.loads(line)
        assert r["sample_id"] == i and r["response"].strip() == CODES[answers[1][i]]
    for split, pair in [("pool", answers), ("dev", [np.load(p / "dev.npy").argmax(1)
                                                   for p in (old,new)])]:
        x, y = pair
        gold = np.array([label for _, label in rows[split][:len(x)]])
        print(split, "same", (x==y).sum(), "/", len(x), "correct", (x==gold).sum(), (y==gold).sum())
        for i in np.flatnonzero(x != y):
            print(i, CODES[x[i]], "->", CODES[y[i]], "gold", CODES[gold[i]], rows[split][i][0])
    print("Identical student scores", np.array_equal(np.load(old/"dev.npy"), np.load(new/"dev.npy")))
    compare(old, new)


if __name__ == "__main__":
    main()
