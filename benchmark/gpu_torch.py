"""The spoken-word net of experiments/ in PyTorch on the graphics card, for a fair comparison.

    python gpu_torch.py <experiments/data> <epochs>

PyTorch runs as it comes: cuDNN picks its fastest way, and it may use TF32, a less exact kind of math the
card does faster. FULL_32=1 turns that off, so both do the same 32-bit math that Bloodnet does. Only training is timed.
"""
import math, os, pathlib, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

folder, epochs = pathlib.Path(sys.argv[1]), int(sys.argv[2])
torch.backends.cudnn.benchmark = True
if os.environ.get("FULL_32"):
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
gpu = torch.device("cuda")


def pictures(part, frames=64, bands=40, rate=16000):
    """The same pictures of pitches as bloodnet.Sound.picture."""
    raw = np.fromfile(folder / f"words-{part}.bin", np.uint8).reshape(-1, 32001)
    hop, size = rate * 16 // 1000, 512
    top = 1127 * math.log(1 + rate / 2 / 700)
    edges = 700 * (np.exp(top * np.arange(bands + 2) / (bands + 1) / 1127) - 1) * size / rate
    k = np.arange(size // 2 + 1)[:, None]
    parts = np.minimum((k - edges[:-2]) / (edges[1:-1] - edges[:-2]), (edges[2:] - k) / (edges[2:] - edges[1:-1])).clip(0)
    fade = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(size) / size)
    picks = np.arange(frames)[:, None] * hop + np.arange(size)
    out = []
    for i in range(0, len(raw), 2000):
        x = raw[i:i + 2000, 1:].copy().view("<i2") / 32768
        x = np.pad(x, ((0, 0), (0, frames * hop + size)))[:, picks] * fade
        loud = np.log((np.abs(np.fft.rfft(x)) ** 2) @ parts + 1e-6)
        loud = (loud - loud.mean((1, 2), keepdims=True)) / np.sqrt(loud.var((1, 2), keepdims=True) + 1e-6)
        out.append(loud.astype(np.float32))
    return torch.tensor(np.concatenate(out))[:, None].to(gpu).contiguous(memory_format=torch.channels_last), torch.tensor(raw[:, 0].astype(np.int64)).to(gpu)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a, self.b = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1)
        self.na, self.nb = nn.GroupNorm(c // 16, c), nn.GroupNorm(c // 16, c)

    def forward(self, x):
        return F.relu(x + self.nb(self.b(F.relu(self.na(self.a(x))))))


def shrink(c_in, c):
    return [nn.Conv2d(c_in, c, 3, padding=1), nn.GroupNorm(c // 16, c), nn.ReLU(), nn.MaxPool2d(2)]


(x, y), (exam_x, exam_y) = pictures("train"), pictures("test")
layers = shrink(1, 32) + shrink(32, 64) + [Block(64)] + shrink(64, 128) + [Block(128)]
BATCH, RATE, SHIFT, classes = 128, 0.003, 4, 35
model = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(layers[-1].b.out_channels, classes)).to(gpu).to(memory_format=torch.channels_last)
print(f"{torch.cuda.get_device_name(0)}, {sum(p.numel() for p in model.parameters())} weights, {len(x)} examples", flush=True)

opt = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.05, fused=True)
steps = epochs * math.ceil(len(x) / BATCH)
warm = max(steps // 20, 1)
pace = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.55 + 0.45 * math.cos(s / steps * math.pi))
high, wide = x.shape[2:]
rows, cols = torch.arange(high, device=gpu), torch.arange(wide, device=gpu)


def vary(batch):
    """Each example moved by up to SHIFT pixels, as in bloodnet."""
    n = len(batch)
    down = torch.randint(-SHIFT, SHIFT + 1, (n, 1, 1), device=gpu)
    right = torch.randint(-SHIFT, SHIFT + 1, (n, 1, 1), device=gpu)
    ys, zs = rows[None, :, None] + down, cols[None, None, :] + right
    inside = ((ys >= 0) & (ys < high) & (zs >= 0) & (zs < wide))[:, None]
    picked = batch[torch.arange(n, device=gpu)[:, None, None], :, ys.clamp(0, high - 1), zs.clamp(0, wide - 1)].permute(0, 3, 1, 2)
    return (picked * inside).contiguous(memory_format=torch.channels_last)


model.train()
torch.cuda.synchronize()
began = time.perf_counter()
for epoch in range(epochs):
    total = torch.zeros((), device=gpu)
    for pick in torch.randperm(len(x), device=gpu).split(BATCH):
        loss = F.cross_entropy(model(vary(x[pick])), y[pick])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        pace.step()
        total += loss.detach() * len(pick)
torch.cuda.synchronize()
ms = (time.perf_counter() - began) * 1000
model.eval()
with torch.no_grad():
    right = sum((model(exam_x[i:i + 256]).argmax(1) == exam_y[i:i + 256]).sum().item() for i in range(0, len(exam_x), 256))
print(f"ms={ms} loss={total.item() / len(x)} accuracy={right / len(exam_x)}")
