"""The small transformer in JAX with Optax, compiled before the clock starts. WHOLE_LOOP compiles the loop too."""
import os, time
import jax, jax.numpy as jnp, optax
import transformer_common as c

w = {k: jnp.array(v) for k, v in c.weights.items()}
data = jnp.array(c.passages)
ahead = jnp.triu(jnp.ones((c.LONG, c.LONG), bool), 1)


def norm(x, gain):
    return x * gain / jnp.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)


def turn(x):
    a, b = x[..., :c.half], x[..., c.half:]
    return jnp.concatenate((a * c.COS - b * c.SIN, a * c.SIN + b * c.COS), -1)


def heads(x):
    return x.reshape(-1, c.LONG, c.HEADS, c.D // c.HEADS).swapaxes(1, 2)


def loss_of(w, part):
    x = w["letters"][part[:, :-1]]
    for l in range(c.LAYERS):
        n = norm(x, w[f"norm{l}"])
        q, k, v = (heads(n @ w[f"{p}{l}"].T) for p in "qkv")
        look = turn(q) @ turn(k).swapaxes(2, 3) / (c.D // c.HEADS) ** 0.5
        said = jax.nn.softmax(jnp.where(ahead, -jnp.inf, look)) @ v
        x = x + said.swapaxes(1, 2).reshape(-1, c.LONG, c.D) @ w[f"o{l}"].T
        n = norm(x, w[f"norm2_{l}"])
        x = x + (n @ w[f"up{l}"].T * jax.nn.silu(n @ w[f"gate{l}"].T)) @ w[f"down{l}"].T
    return optax.softmax_cross_entropy_with_integer_labels(norm(x, w["norm"]) @ w["scores"].T, part[:, 1:]).mean()


rates = jnp.array(c.rates)
opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(lambda s: rates[s], weight_decay=c.DECAY))


@jax.jit
def step(w, memory, part):
    loss, slope = jax.value_and_grad(loss_of)(w, part)
    change, memory = opt.update(slope, memory, w)
    return optax.apply_updates(w, change), memory, loss


@jax.jit
def whole(w, memory, data):
    def one(state, part):
        w, memory, loss = step(*state, part)
        return (w, memory), loss
    return jax.lax.scan(one, (w, memory), data)[1]


memory = opt.init(w)
if os.environ.get("WHOLE_LOOP"):
    run = whole.lower(w, memory, data).compile()
    began = time.perf_counter()
    losses = [l.item() for l in run(w, memory, data)]
else:
    step(w, memory, data[0])[2].item()
    losses = []
    began = time.perf_counter()
    for s in range(c.steps):
        w, memory, loss = step(w, memory, data[s])
        losses.append(loss)
    losses = [l.item() for l in losses]
c.report((time.perf_counter() - began) * 1000, losses)
