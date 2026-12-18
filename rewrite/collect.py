"""Stage 0A. From project root run python -m rewrite.collect --limit 16."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from blackbox.teacher import MODEL, REVISION, TextTeacher
from task import CODES, ROOT, signature, splits
from .data import RULES, make_row, teacher_prompt, validate_rows

CACHE = ROOT / "runs_blackbox/teacher"
PILOT = 16
BATCH = 4
MAX_NEW = 128


def load_labels(path: Path) -> list[int]:
    meta = json.loads((path / "metrics.json").read_text())
    expected = dict(mode="cache", model=MODEL, revision=REVISION, sha=signature(),
                    source="generate_greedy_text", smoke=False, quant=True, queries=256)
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("Expected the E1 black-box greedy teacher cache")
    labels = np.load(path / "answers.npy", allow_pickle=False)
    if labels.shape != (256,) or labels.dtype.kind not in "iu":
        raise ValueError("Expected 256 integer labels")
    records = (path / "greedy.jsonl").read_text().splitlines()
    for i, (label, line) in enumerate(zip(labels.tolist(), records, strict=True)):
        r = json.loads(line)
        if (not 0 <= label < len(CODES) or r["sample_id"] != i
                or r["label"] != label or r["response"].strip() != CODES[label]):
            raise ValueError(f"Teacher cache mismatch at {i}")
    return labels.tolist()


def completion(ids: list[int], stop_ids: list[int]) -> tuple[list[int], int, str]:
    for j, token in enumerate(ids):
        if token in stop_ids:
            return ids[:j], j + 1, "eos"
    return ids, len(ids), "length"


@torch.inference_mode()
def generate(api: TextTeacher, queries: list[str]) -> list[dict]:
    tok = api.tok
    texts = [
        tok.apply_chat_template([dict(role="user", content=teacher_prompt(q))],
                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for q in queries
    ]
    batch = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt")
    width = batch.input_ids.shape[1]
    if width > 256:
        raise ValueError("Prompt exceeds 256 tokens")
    lengths = batch.attention_mask.sum(1).tolist()
    ids = api.model.generate(
        **batch.to("cuda"), do_sample=False, num_beams=1, use_cache=True,
        max_new_tokens=MAX_NEW, pad_token_id=tok.pad_token_id,
        temperature=None, top_p=None, top_k=None, return_dict_in_generate=False,
    )
    results = []
    for text, n, tail in zip(texts, lengths, ids[:, width:].tolist(), strict=True):
        tokens, count, stop = completion(tail, api.model.generation_config.eos_token_id)
        results.append(dict(response=tok.decode(tokens, clean_up_tokenization_spaces=False),
                            input_tokens=n, output_tokens=count, stop=stop,
                            prompt_sha256=hashlib.sha256(text.encode()).hexdigest()))
    return results


def collect(api: TextTeacher, load_seconds: float, out: Path) -> None:
    labels = load_labels(CACHE)
    queries = [q for q, _ in splits()["pool"][:PILOT]]
    out.mkdir(parents=True, exist_ok=False)
    rows, attempts = [], []
    start = time.perf_counter()
    with (out / "attempts.jsonl").open("x", encoding="utf8") as f:
        for offset in range(0, PILOT, BATCH):
            begin = time.perf_counter()
            result = generate(api, queries[offset:offset+BATCH])
            elapsed = time.perf_counter() - begin
            for i, item in enumerate(result, offset):
                attempt = dict(sample_id=i, query=queries[i], batch=offset // BATCH,
                               batch_seconds=elapsed, **item)
                print(json.dumps(attempt, ensure_ascii=False), file=f, flush=True)
                attempts.append(attempt)
                rows.append(make_row(i, queries[i], labels[i], item["response"].strip()))
            print("Generated", len(rows), "of", PILOT, flush=True)
    meta = dict(stage="0A", status="preview", model=MODEL, revision=REVISION,
                quant="NF4", sha=signature(), label_source="runs_blackbox/teacher",
                rules=RULES, rules_sha256=hashlib.sha256(RULES.encode()).hexdigest(),
                batch_size=BATCH, max_new_tokens=MAX_NEW, do_sample=False, enable_thinking=False,
                queries=len(rows), load_seconds=load_seconds, generation_seconds=time.perf_counter()-start,
                input_tokens=sum(a["input_tokens"] for a in attempts),
                output_tokens=sum(a["output_tokens"] for a in attempts),
                peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
    (out / "pilot_metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    validate_rows(rows, queries)
    if any(a["stop"] != "eos" for a in attempts):
        raise ValueError("Truncated output. Review attempts.jsonl")
    with (out / "preview.jsonl").open("x", encoding="utf8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, choices=[PILOT], default=PILOT)
    p.add_argument("--out", type=Path, default=ROOT / "runs_rewrite/teacher")
    args = p.parse_args()
    if args.out.exists():
        p.error("Output exists. Use --out with a new directory.")
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    api = TextTeacher()
    torch.cuda.synchronize()
    collect(api, time.perf_counter() - start, args.out)
