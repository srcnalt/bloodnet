"""The photo and speech nets in JAX with Optax, compiled before the clock starts. WHOLE_LOOP compiles the loop too."""
import os, time
import jax, jax.numpy as jnp, numpy as np, optax
import cnn_common as c

x, y, exam = jnp.array(c.x), jnp.array(c.y), jnp.array(c.exam_x)
w = [jnp.array(v if v.ndim == 1 or i == len(c.weights) - 2 else v.transpose(1, 2, 3, 0)) for i, v in enumerate(c.weights)]
# The last batch of an epoch is short: it's filled up with examples that count for nothing.
picks = jnp.array(np.stack([np.pad(b, (0, c.BATCH - len(b))) for b in c.batches]))
sizes = jnp.array([len(b) for b in c.batches])


def scores(w, x, key=None):
    for l in range(len(c.channels)):
        x = jax.lax.conv_general_dilated(x, w[2 * l], (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")) + w[2 * l + 1]
        x = jax.lax.reduce_window(jax.nn.relu(x), -jnp.inf, jax.lax.max, (1, 2, 2, 1), (1, 2, 2, 1), "VALID")
    if key is not None and c.DROP:
        x = jnp.where(jax.random.uniform(key, x.shape) < c.DROP, 0, x / (1 - c.DROP))
    return x.reshape(len(x), -1) @ w[-2].reshape(10, -1).T + w[-1]


def loss_of(w, pick, size, key):
    losses = optax.softmax_cross_entropy_with_integer_labels(scores(w, x[pick], key), y[pick])
    return (losses * (jnp.arange(c.BATCH) < size)).sum() / size


rates = jnp.array(c.rates)
opt = optax.adamw(lambda s: rates[s], weight_decay=c.DECAY)


@jax.jit
def step(w, memory, pick, size, key):
    loss, slope = jax.value_and_grad(loss_of)(w, pick, size, key)
    change, memory = opt.update(slope, memory, w)
    return optax.apply_updates(w, change), memory, loss * size


@jax.jit
def whole(w, memory, keys):
    def one(state, part):
        w, memory, loss = step(*state, *part)
        return (w, memory), loss
    return jax.lax.scan(one, (w, memory), (picks, sizes, keys))


memory, keys = opt.init(w), jax.random.split(jax.random.key(1), c.steps)
if os.environ.get("WHOLE_LOOP"):
    run = whole.lower(w, memory, keys).compile()
    began = time.perf_counter()
    (w, _), losses = run(w, memory, keys)
    losses = losses.tolist()
else:
    step(w, memory, picks[0], sizes[0], keys[0])[2].item()
    losses = []
    began = time.perf_counter()
    for s in range(c.steps):
        w, memory, loss = step(w, memory, picks[s], sizes[s], keys[s])
        losses.append(loss)
    losses = [l.item() for l in losses]
ms = (time.perf_counter() - began) * 1000
c.report(ms, losses, (scores(w, exam).argmax(1) == jnp.array(c.exam_y)).mean().item())
