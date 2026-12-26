"""The photo and speech nets in PyTorch. ONE_THREAD keeps it to a single thread."""
import os, time
import torch, torch.nn.functional as F
import cnn_common as c

if os.environ.get("ONE_THREAD"):
    torch.set_num_threads(1)
kind = {"memory_format": torch.channels_last} if os.environ.get("CHANNELS_LAST") else {}
x, exam = (torch.tensor(v).permute(0, 3, 1, 2).contiguous(**kind) for v in (c.x, c.exam_x))
y = torch.tensor(c.y)
w = [torch.tensor(v) if v.ndim == 1 else torch.tensor(v).permute(0, 3, 1, 2).contiguous() for v in c.weights]
for v in w:
    v.requires_grad_()


def scores(x, learns):
    for l in range(len(c.channels)):
        x = F.max_pool2d(F.relu(F.conv2d(x, w[2 * l], w[2 * l + 1], padding=1)), 2)
    if c.DROP:
        x = F.dropout(x, c.DROP, learns)
    return F.linear(x.flatten(1), w[-2].flatten(1), w[-1])


opt = torch.optim.AdamW(w, lr=c.RATE, betas=(0.9, 0.999), eps=1e-8, weight_decay=c.DECAY, fused=True)
batches = [torch.tensor(b) for b in c.batches]
losses = []
began = time.perf_counter()
for step, pick in enumerate(batches):
    loss = F.cross_entropy(scores(x[pick], True), y[pick])
    opt.zero_grad()
    loss.backward()
    opt.param_groups[0]["lr"] = c.rates[step]
    opt.step()
    losses.append(loss.item() * len(pick))
ms = (time.perf_counter() - began) * 1000
with torch.no_grad():
    c.report(ms, losses, (scores(exam, False).argmax(1) == torch.tensor(c.exam_y)).float().mean().item())
