"""Nested label-only sampling. Run python -m blackbox.sample."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from task import splits, signature, PROMPT
from .teacher import TextTeacher, MODEL, REVISION
from .collect import parse

ROOT = Path("runs_blackbox/sampling")
SEED = 20261218


def main():
    rows = splits()["pool"][:256]
    sha = signature()
    ROOT.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    api = TextTeacher()
    torch.cuda.synchronize()
    ready = time.perf_counter()
    torch.manual_seed(SEED)
    counts = np.zeros((256, 8), dtype=np.int64)
    attempts = np.zeros(256, dtype=np.int64)
    batches = 0
    with (ROOT/"samples.jsonl").open("x", encoding="utf8") as f:
        for k in (5, 10, 20):
            while True:
                todo = np.flatnonzero(counts.sum(1) < k)
                if not len(todo):
                    break
                if max(attempts[todo]) >= 200:
                    raise RuntimeError("200 attempts reached, inspect raw samples")
                for i in range(0, len(todo), 16):
                    indices = todo[i:i+16]
                    answers = api.query([PROMPT+rows[j][0] for j in indices], sample=True)
                    batches += 1
                    for j, text in zip(indices, answers, strict=True):
                        attempts[j] += 1
                        label = parse(text)
                        if label is not None:
                            counts[j,label] += 1
                        print(json.dumps(dict(sample_id=int(j), attempt=int(attempts[j]),
                                             response=text, label=label)), file=f)
                    if batches == 1 or batches % 64 == 0:
                        print("valid", counts.sum(), "/", attempts.sum(), "seconds", time.perf_counter()-ready)
                f.flush()
            out = ROOT/f"k{k}"
            out.mkdir()
            np.save(out/"probs.npy", counts.astype(np.float32)/k)
            meta = dict(mode="cache", smoke=False, source="sample_text", model=MODEL,
                        revision=REVISION, sha=sha, temperature=2., top_k=0, top_p=1.,
                        sample_seed=SEED, k=k, queries=int(attempts.sum()), batches=batches,
                        input_tokens=api.input_tokens, output_tokens=int(attempts.sum()),
                        load_seconds=ready-start, label_seconds=time.perf_counter()-ready,
                        peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
            (out/"metrics.json").write_text(json.dumps(meta, indent=2))
            print(meta)


if __name__ == "__main__":
    main()
