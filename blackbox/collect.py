"""Run from project root with python -m blackbox.collect."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from task import CODES, PROMPT, signature, splits
from .teacher import MODEL, REVISION, TextTeacher

OUT = Path("runs_blackbox/teacher")


def parse(text):
    token = text.strip()
    return CODES.index(token) if len(token) == 1 and token in CODES else None


def main():
    rows = splits()["pool"][:256]
    sha = signature()
    OUT.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    print("Loading", MODEL, flush=True)
    api = TextTeacher()
    torch.cuda.synchronize()
    ready = time.perf_counter()
    labels = []
    with (OUT / "greedy.jsonl").open("x", encoding="utf8") as f:
        for i in range(0, len(rows), 4):
            prompts = [PROMPT + question for question, _ in rows[i:i+4]]
            for j, text in enumerate(api.query(prompts)):
                label = parse(text)
                labels.append(label)
                print(json.dumps(dict(sample_id=i+j, response=text, label=label)), file=f)
            f.flush()
            if len(labels) % 16 == 0:
                print(len(labels), "invalid", labels.count(None), flush=True)
    elapsed = time.perf_counter() - ready
    if len(labels) != 256 or None in labels:
        raise ValueError("Incomplete labels. Inspect greedy.jsonl before training.")
    np.save(OUT / "answers.npy", np.asarray(labels, dtype=np.uint8))
    meta = dict(mode="cache", source="generate_greedy_text", model=MODEL,
                revision=REVISION, sha=sha, smoke=False, quant=True, eval_bs=4,
                queries=len(labels), batches=64, input_tokens=api.input_tokens,
                output_tokens=len(labels), load_seconds=ready-start, label_seconds=elapsed,
                peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
    (OUT / "metrics.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    main()
