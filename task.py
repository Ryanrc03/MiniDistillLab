"""固定新任务和数据索引，训练标签只用于 gold 对照。"""

import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
D = ROOT / "data"
LABELS = {
    "card_payment_fee_charged": "Fee for paying by card",
    "cash_withdrawal_charge": "Fee for withdrawing cash at an ATM",
    "transfer_fee_charged": "Fee for sending a bank transfer",
    "card_payment_not_recognised": "Unknown card purchase I did not make",
    "cash_withdrawal_not_recognised": "Unknown ATM withdrawal I did not make",
    "direct_debit_payment_not_recognised": "Unknown direct debit from my account",
    "wrong_amount_of_cash_received": "ATM dispensed the wrong amount of cash",
    "declined_cash_withdrawal": "ATM withdrawal declined or failed",
}
CODES = "ABCDEFGH"
PROMPT = (
    "Which intent matches the customer message? Reply with one letter only.\n"
    + "\n".join(f"{c}. {v}" for c, v in zip(CODES, LABELS.values()))
    + "\nMessage: "
)


def raw(split):
    with (D / (split + ".csv")).open(encoding="utf8", newline="") as f:
        return [
            (a["text"].strip(), list(LABELS).index(a["category"]))
            for a in csv.DictReader(f)
            if a["category"] in LABELS
        ]


def key(x):
    return re.sub(r"[\W_]+", "", x.casefold())


def build():
    test = raw("test")
    assert len(test) == 320
    seen = {key(x) for x, _ in test}
    train = []
    for x, y in raw("train"):
        if key(x) not in seen:
            seen.add(key(x))
            train.append((x, y))
    rng = random.Random(20261217)
    rng.shuffle(train)
    dev = []
    pool = []
    counts = Counter()
    for x, y in train:
        if counts[y] < 20:
            dev.append((x, y))
            counts[y] += 1
        else:
            pool.append((x, y))
    rng.shuffle(pool)
    assert len(pool) >= 1024 and len(dev) == 160
    return {"pool": pool[:1024], "dev": dev, "test": test}, len(train), len(pool) - 1024


def splits():
    data, _, _ = build()
    return data


def signature():
    data = splits()
    return hashlib.sha256(
        json.dumps([PROMPT, data], ensure_ascii=False).encode()
    ).hexdigest()


if __name__ == "__main__":
    d, n, extra = build()
    print("raw / clean / unused", len(raw("train")), n, extra)
    print("sha", signature())
    for k, v in d.items():
        print(k, len(v), Counter(y for _, y in v))
    for n in [64, 128, 256, 512, 1024]:
        print(n, Counter(y for _, y in d["pool"][:n]))
