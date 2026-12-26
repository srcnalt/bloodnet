"""PyTorch, the usual way."""
import os, time
import torch
from net_common import settings, load, start, orders, report

if os.environ.get("ONE_THREAD"):
    torch.set_num_threads(1)
path, epochs, sizes = settings()
X, Y, EX, EY = (torch.tensor(a) for a in load(path))
parts = []
for w in start(sizes):
    layer = torch.nn.Linear(len(w[0]), len(w))
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(w))
        layer.bias.zero_()
    parts += [layer, torch.nn.ReLU()]
net = torch.nn.Sequential(*parts[:-1])
plan = torch.tensor(orders(len(X), epochs))
opt = torch.optim.SGD(net.parameters(), lr=0.05, momentum=0.9, fused=True)

began = time.perf_counter()
for order in plan:
    loss = 0.0
    for part in order.split(32):
        out = torch.nn.functional.cross_entropy(net(X[part]), Y[part])
        opt.zero_grad()
        out.backward()
        opt.step()
        loss += out.item() * len(part)
    loss /= len(order)
ms = (time.perf_counter() - began) * 1000
with torch.no_grad():
    report(ms, loss, (net(EX).argmax(1) == EY).double().mean().item())
