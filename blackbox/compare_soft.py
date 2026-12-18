"""Post-training audit. Only this offline comparison reads teacher logits."""
import json
from pathlib import Path

import numpy as np

from compare import compare
from task import splits, signature, CODES


def metrics(path):
    m = json.loads((path / "metrics.json").read_text())
    assert m["sha"] == signature()
    return m


def main():
    root = Path("runs_blackbox")
    samples = root / "sampling"
    hard = root / "bb_hard"
    white = Path("runs/t8_s06_256_soft_11")
    z = np.load("runs/t8/pool.npy")[:256].astype(float) / 2
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    y = np.array([v for _,v in splits()["dev"]])
    lines = (samples/"samples.jsonl").read_text().splitlines()
    previous = None
    for k in (5,10,20):
        cache = samples/f"k{k}"
        student = root/f"bb_soft_{k}"
        info, m = metrics(cache), metrics(student)
        assert m["actual_steps"] == 64 and m["k"] == info["k"] == k
        assert (student/"adapter_model.safetensors").stat().st_size
        counts = np.zeros((256,8), int)
        for line in lines[:info["queries"]]:
            r = json.loads(line)
            text = r["response"].strip()
            if text in list(CODES):
                counts[r["sample_id"], CODES.index(text)] += 1
        assert (counts.sum(1)==k).all()
        q = counts/k
        np.testing.assert_allclose(q,np.load(cache/"probs.npy"))
        mid = (p+q)/2
        def kl(a):
            return (a*np.log(np.maximum(a,1e-100)/mid)).sum(1)
        js = (kl(p)+kl(q))/2
        print(k, "JS nats", js.mean(), "one-hot", (q.max(1)==1).sum(),
              "top ties", ((counts==counts.max(1,keepdims=True)).sum(1)>1).sum(),
              "train", m["train_seconds"], "acc", m["dev"]["acc"], "F1", m["dev"]["macro_f1"])
        pred = np.load(student/"dev.npy").argmax(1)
        print("correct by class", np.bincount(y[pred==y], minlength=8))
        for ref in [hard, white, previous]:
            if ref:
                print("vs",ref)
                compare(ref,student)
        previous = student
    assert len(lines) == info["queries"]


if __name__ == "__main__":
    main()
