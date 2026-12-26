"""The small transformer in PyTorch, with its own fast attention and AdamW."""
import os, time
import torch, torch.nn.functional as F
import transformer_common as c

if os.environ.get("ONE_THREAD"):
    torch.set_num_threads(1)
if os.environ.get("THREADS"):
    torch.set_num_threads(int(os.environ["THREADS"]))
w = {k: torch.nn.Parameter(torch.from_numpy(v.copy())) for k, v in c.weights.items()}
cos, sin = torch.from_numpy(c.COS), torch.from_numpy(c.SIN)
data = torch.from_numpy(c.passages).long()


def norm(x, gain):
    return F.rms_norm(x, (c.D,), gain, 1e-5)


def turn(x):
    a, b = x[..., :c.half], x[..., c.half:]
    return torch.cat((a * cos - b * sin, a * sin + b * cos), -1)


def heads(x):
    return x.view(-1, c.LONG, c.HEADS, c.D // c.HEADS).transpose(1, 2)


def scores(ids):
    x = w["letters"][ids]
    for l in range(c.LAYERS):
        n = norm(x, w[f"norm{l}"])
        q, k, v = (heads(F.linear(n, w[f"{p}{l}"])) for p in "qkv")
        said = F.scaled_dot_product_attention(turn(q), turn(k), v, is_causal=True)
        x = x + F.linear(said.transpose(1, 2).reshape(-1, c.LONG, c.D), w[f"o{l}"])
        n = norm(x, w[f"norm2_{l}"])
        x = x + F.linear(F.linear(n, w[f"up{l}"]) * F.silu(F.linear(n, w[f"gate{l}"])), w[f"down{l}"])
    return F.linear(norm(x, w["norm"]), w["scores"])


opt = torch.optim.AdamW(w.values(), lr=c.RATE, betas=(0.9, 0.999), eps=1e-8, weight_decay=c.DECAY, fused=True)
if os.environ.get("COMPILE"):
    scores = torch.compile(scores)
    scores(data[0, :, :-1]).sum().backward()
    opt.zero_grad()
losses = []
began = time.perf_counter()
for step in range(c.steps):
    loss = F.cross_entropy(scores(data[step, :, :-1]).flatten(0, 1), data[step, :, 1:].flatten())
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(w.values(), 1.0)
    opt.param_groups[0]["lr"] = c.rates[step]
    opt.step()
    losses.append(loss.item())
c.report((time.perf_counter() - began) * 1000, losses)
