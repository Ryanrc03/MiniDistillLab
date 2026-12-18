from collections import Counter

import torch
import torch.nn.functional as F

from run import batches, loss_fn
from suite import grid
from task import build, key, signature

print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
if torch.cuda.is_available():
    print(
        "GPU",
        torch.cuda.get_device_name(0),
        "free/total GiB",
        [round(x / 2**30, 2) for x in torch.cuda.mem_get_info()],
        "BF16",
        torch.cuda.is_bf16_supported(),
    )
else:
    print("没有可用的 CUDA，下面只做逻辑验证。")
d, n, extra = build()
print("训练池 / 开发 / 测试", *[len(s) for s in d.values()])
sets = [set(key(x) for x, y in a) for a in d.values()]
assert sum(map(len, sets)) == len(set.union(*sets))
assert signature() == "2d107746c08940c20cc2fa5cf24ab845630cd2c5c711e732731e7c65400c1712"
for size in [64, 128, 256, 512, 1024]:
    counts = Counter(i for b in batches(size, 64, 11) for i in b)
    assert len(counts) == size and set(counts.values()) == {1024 // size}
for t in ["t4", "t8"]:
    for s, num in [("lean", 10), ("core", 13), ("dense", 6), ("repeat", 6)]:
        jobs = grid(s, t)
        assert len(jobs) == len(set(jobs)) == num
torch.manual_seed(11)
z = torch.randn(16, 8, requires_grad=True)
teacher = torch.randn(16, 8)
hard = loss_fn(z, teacher.argmax(-1), "hard")
soft = loss_fn(z, teacher, "soft")
assert abs(float(loss_fn(teacher, teacher, "soft"))) < 1e-5
p = (teacher / 2).softmax(-1)
torch.testing.assert_close(
    soft, 4 * (p * (p.log() - F.log_softmax(z / 2, -1))).sum(1).mean()
)
mix = loss_fn(z, teacher, "mix")
torch.testing.assert_close(mix, 0.5 * (hard + soft))
mix.backward()
assert torch.isfinite(z.grad).all()
torch.testing.assert_close(loss_fn(z, p, "bb_soft"), soft)
one_hot = F.one_hot(teacher.argmax(1), 8).float()
sample_loss = loss_fn(z, one_hot, "bb_soft")
torch.testing.assert_close(sample_loss, 4 * F.cross_entropy(z / 2, teacher.argmax(1)))
assert torch.isfinite(torch.autograd.grad(sample_loss, z)[0]).all()
print("OK: sampled KL, including zero counts")
print("OK: split, sampling, grid, CE / KL / mix")
