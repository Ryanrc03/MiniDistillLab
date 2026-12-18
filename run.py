"""单卡、分进程的离线类别蒸馏。每次只加载一个模型。"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from task import CODES, PROMPT, signature, splits


def loss_fn(student, teacher, mode, T=2.0):
    if mode in ("hard", "gold"):
        return F.cross_entropy(student, teacher.long())
    # Sampling frequencies already represent probabilities at temperature T.
    target = teacher.detach() if mode == "bb_soft" else F.softmax(teacher.detach() / T, -1)
    soft = T**2 * F.kl_div(
        F.log_softmax(student / T, -1),
        target,
        reduction="batchmean",
    )
    if mode in ("soft", "bb_soft"):
        return soft
    if mode == "mix":
        return 0.5 * F.cross_entropy(student, teacher.argmax(-1)) + 0.5 * soft
    raise ValueError(mode)


def batches(n, steps, seed):
    order = list(range(n))
    rng = random.Random(seed)
    for step in range(steps):
        pos = (step * 16) % n
        if pos == 0:
            rng.shuffle(order)
        yield order[pos : pos + 16]


def metrics(z, y):
    p = z.argmax(1)
    m = np.bincount(y * 8 + p, minlength=64).reshape(8, 8)
    f = 2 * m.diagonal() / (m.sum(0) + m.sum(1)).clip(min=1)
    return dict(
        acc=float((p == y).mean()),
        macro_f1=float(f.mean()),
        counts=m.sum(0).tolist(),
        confusion=m.tolist(),
    )


def encode(tok, rows):
    texts = [
        tok.apply_chat_template(
            [dict(role="user", content=PROMPT + x)],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for x, _ in rows
    ]
    ids = tok(texts, add_special_tokens=False)["input_ids"]
    if max(map(len, ids)) > 256:
        raise ValueError("当前模板超过 256 tokens，请先核对模型版本。")
    return ids


def load_model(name, device, quant):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(name)
    dtype = (
        torch.float32
        if device == "cpu"
        else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    )
    opts = dict(
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        device_map={"": 0 if device == "cuda" else "cpu"},
    )
    if quant:
        assert device == "cuda", "NF4 需要 CUDA 环境"
        opts["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(name, **opts)
    model.config.use_cache = False
    return tok, model


def score(net, tok, ids):
    device = net.get_input_embeddings().weight.device
    a = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(s) for s in ids], batch_first=True, padding_value=tok.pad_token_id
    ).to(device)
    lengths = torch.tensor(list(map(len, ids)), device=device)
    mask = torch.arange(a.size(1), device=device)[None, :] < lengths[:, None]
    base = net.get_base_model() if hasattr(net, "peft_config") else net
    hidden = base.model(
        input_ids=a, attention_mask=mask, use_cache=False
    ).last_hidden_state
    last = hidden[torch.arange(len(ids), device=device), lengths - 1]
    codes = [tok.encode(c, add_special_tokens=False) for c in CODES]
    assert all(len(c) == 1 for c in codes)
    head = base.get_output_embeddings().weight[[c[0] for c in codes]]
    return F.linear(last.float(), head.float())


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def evaluate(net, tok, ids, bs):
    net.eval()
    z = []
    sync()
    start = time.perf_counter()
    for i in range(0, len(ids), bs):
        z.append(score(net, tok, ids[i : i + bs]).cpu())
    sync()
    return torch.cat(z).numpy(), time.perf_counter() - start


def main(a):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import set_seed

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not a.cpu:
        sys.exit("未发现 CUDA。请检查驱动及 PyTorch。仅 CPU 验证可加 --cpu。")
    if a.steps < 1 or a.eval_bs < 1:
        raise ValueError("steps / eval-bs must be positive")
    if a.mode == "train" and a.n % 16:
        raise ValueError("n must be divisible by 16")
    if a.adapter and a.mode != "test":
        raise ValueError("新训练必须从同一基座开始")
    if a.mode == "train" and a.quant:
        raise ValueError("当前实验学生采用 BF16/FP16 LoRA")
    if a.mode == "train" and a.kind != "gold" and not a.teacher:
        raise ValueError("需要 --teacher 指定缓存目录")
    if a.mode == "test" and a.smoke:
        raise ValueError("smoke 不访问测试集")
    if a.adapter:
        cfg = json.loads((Path(a.adapter) / "metrics.json").read_text())
        assert (
            cfg["model"] == a.model
            and cfg["sha"] == signature()
            and not cfg["smoke"]
            and not a.quant
        )
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("请换一个空的输出目录，以保留旧实验结果")
    out.mkdir(parents=True, exist_ok=True)
    set_seed(a.seed)
    torch.set_num_threads(4)
    rows = splits()
    meta = dict(vars(a), device=device, sha=signature(), torch=str(torch.__version__))
    if device == "cuda":
        meta["gpu"] = torch.cuda.get_device_name(0)
        meta["free_start_GiB"] = torch.cuda.mem_get_info()[0] / 2**30
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    tok, net = load_model(a.model, device, a.quant)
    meta["revision"] = getattr(net.config, "_commit_hash", None)
    if a.adapter:
        net = PeftModel.from_pretrained(net, a.adapter)
    sync()
    meta["load_seconds"] = time.perf_counter() - start
    split = "test" if a.mode == "test" else "dev"
    ev = rows[split] if not a.smoke else rows[split][:2]
    ids = encode(tok, ev)
    y = np.array([y for _, y in ev])
    if a.mode == "train":
        pool = rows["pool"][: a.n]
        train_ids = encode(tok, pool)
        if a.kind == "gold":
            targets = torch.tensor([y for _, y in pool])
        else:
            path = Path(a.teacher)
            details = json.loads((path / "metrics.json").read_text())
            assert details["sha"] == signature() and details["mode"] == "cache"
            if not a.smoke:
                assert not details["smoke"]
            meta["teacher_model"] = details["model"]
            if a.kind == "bb_soft":
                if details.get("source") != "sample_text" or details["temperature"] != 2.0:
                    raise ValueError("Expected sampled probabilities at T=2")
                meta["k"] = details["k"]
            filename = {"hard": "answers.npy", "bb_soft": "probs.npy"}.get(a.kind, "pool.npy")
            targets = torch.from_numpy(
                np.load(
                    path / filename,
                    allow_pickle=False,
                )[: a.n]
            )
            assert (
                targets.shape == ((a.n,) if a.kind == "hard" else (a.n, 8))
                and torch.isfinite(targets).all()
            )
            if a.kind == "bb_soft":
                assert (targets >= 0).all()
                torch.testing.assert_close(targets.sum(1), torch.ones(a.n))
        net = get_peft_model(
            net,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                target_modules=["q_proj", "v_proj"],
            ),
        )
        if not a.no_checkpoint:
            net.enable_input_require_grads()
            net.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        net.train()
        net.print_trainable_parameters()
        params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.01)
        steps = 1 if a.smoke else a.steps
        elapsed = []
        for step, idx in enumerate(batches(a.n, steps, a.seed)):
            sync()
            begin = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            total = 0.0
            if a.smoke:
                idx = idx[: a.micro]
            for j in range(0, len(idx), a.micro):
                b = idx[j : j + a.micro]
                z = score(net, tok, [train_ids[k] for k in b])
                loss = loss_fn(z, targets[b].to(device), a.kind) * len(b) / len(idx)
                loss.backward()
                total += float(loss.detach())
            grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            if step == 0:
                assert float(grad) > 0
            opt.step()
            sync()
            elapsed.append(time.perf_counter() - begin)
            if (step + 1) % 8 == 0 or step == 0:
                print(
                    "step",
                    step + 1,
                    "loss",
                    round(total, 4),
                    "seconds",
                    round(elapsed[-1], 3),
                    flush=True,
                )
        meta.update(
            train_seconds=sum(elapsed),
            step_median_s=float(np.median(elapsed[1:] or elapsed)),
            actual_steps=steps,
        )
        net.save_pretrained(out)
        tok.save_pretrained(out)
    z, seconds = evaluate(net, tok, ids, a.eval_bs)
    np.save(out / (split + ".npy"), z)
    meta[split] = metrics(z, y)
    meta["eval_seconds"] = seconds
    meta["eval_ms_per_example"] = 1000 * seconds / len(ids)
    if a.mode == "cache":
        pool = rows["pool"][: 16 if a.smoke else 1024]
        logits, cost = evaluate(net, tok, encode(tok, pool), a.eval_bs)
        assert np.isfinite(logits).all()
        np.save(out / "pool.npy", logits)
        np.save(out / "answers.npy", logits.argmax(-1).astype(np.uint8))
        meta.update(
            label_seconds=cost,
            pool_histogram=np.bincount(logits.argmax(1), minlength=8).tolist(),
        )
    if device == "cuda":
        meta.update(
            peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
        )
    meta["total_seconds"] = time.perf_counter() - start
    (out / "metrics.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["dev", "cache", "train", "test"])
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--out", required=True)
    p.add_argument("--teacher")
    p.add_argument("--adapter")
    p.add_argument("--quant", action="store_true", help="教师 NF4")
    p.add_argument("--kind", choices=["hard", "soft", "mix", "gold", "bb_soft"], default="hard")
    p.add_argument("--n", type=int, choices=[16, 64, 128, 256, 512, 1024], default=256)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--micro", type=int, choices=[1, 2, 4, 8, 16], default=2)
    p.add_argument("--eval-bs", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-checkpoint", action="store_true")
    p.add_argument("--cpu", action="store_true")
    main(p.parse_args())
