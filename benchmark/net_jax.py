"""JAX with Optax. The training step is compiled; with WHOLE_LOOP the loop around it is compiled too."""
import os, time
import jax, jax.numpy as jnp, optax
from net_common import settings, load, start, orders, report

path, epochs, sizes = settings()
X, Y, EX, EY = (jnp.array(a) for a in load(path))
first = [(jnp.array(w).T, jnp.zeros(len(w))) for w in start(sizes)]
plan = jnp.array(orders(len(X), epochs))
opt = optax.sgd(0.05, momentum=0.9)


def scores(net, x):
    for w, b in net[:-1]:
        x = jax.nn.relu(x @ w + b)
    w, b = net[-1]
    return x @ w + b


def loss_of(net, x, y):
    return optax.softmax_cross_entropy_with_integer_labels(scores(net, x), y).mean()


def step(state, part):
    net, memory = state
    loss, slope = jax.value_and_grad(loss_of)(net, X[part], Y[part])
    change, memory = opt.update(slope, memory)
    return (optax.apply_updates(net, change), memory), loss * len(part)


full = len(X) // 32 * 32


@jax.jit
def whole(state, plan):
    def epoch(state, order):
        state, losses = jax.lax.scan(step, state, order[:full].reshape(-1, 32))
        state, last = step(state, order[full:])
        return state, (losses.sum() + last) / len(order)
    return jax.lax.scan(epoch, state, plan)


one = jax.jit(step)


def train(plan):
    state = (first, opt.init(first))
    if os.environ.get("WHOLE_LOOP"):
        state, losses = whole(state, plan)
        return state[0], losses[-1].item()
    for order in plan:
        loss = 0.0
        for i in range(0, len(order), 32):
            state, part = one(state, order[i:i + 32])
            loss += part
    return state[0], loss.item() / len(plan[0])


# Compiling happens on the first call, and is not timed.
began = time.perf_counter()
train(plan)
warm = (time.perf_counter() - began) * 1000
began = time.perf_counter()
net, loss = train(plan)
ms = (time.perf_counter() - began) * 1000
if os.environ.get("SHOW_FIRST"):
    print(f"first run, compiling included: {warm:.0f} ms")
report(ms, loss, (scores(net, EX).argmax(1) == EY).mean().item())
