"""The same examples, order and starting weights that the Blood versions of the photo and speech nets use.

    python cnn_torch.py clothes <experiments/data> <epochs>
"""
import math, pathlib, sys, wave
import numpy as np

job, folder, epochs = sys.argv[1], pathlib.Path(sys.argv[2]), int(sys.argv[3])
RATE, DECAY = 0.002, 0.01


def words(seed, k):
    z = np.uint64(seed) + (k.astype(np.uint64) + np.uint64(1)) * np.uint64(11400714819323198485)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(13787848793156543929)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(10723151780598845931)
    return z ^ (z >> np.uint64(31))


def photos(name):
    x = np.frombuffer((folder / f"{name}-images-idx3-ubyte").read_bytes(), np.uint8, offset=16).reshape(-1, 28, 28, 1)
    y = np.frombuffer((folder / f"{name}-labels-idx1-ubyte").read_bytes(), np.uint8, offset=8)
    return x.astype(np.float32) / 255, y.astype(np.int64)


def picture(path, frames=64, bands=32):
    with wave.open(str(path)) as f:
        rate, x = f.getframerate(), np.frombuffer(f.readframes(f.getnframes()), np.int16) / 32768
    hop = rate * 16 // 1000
    size = 1
    while size < hop * 2:
        size *= 2
    x = np.pad(x, (0, frames * hop + size))
    x = x[np.arange(frames)[:, None] * hop + np.arange(size)] * (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(size) / size))
    power = np.abs(np.fft.rfft(x)) ** 2
    top = 1127 * math.log(1 + rate / 2 / 700)
    edges = 700 * (np.exp(top * np.arange(bands + 2) / (bands + 1) / 1127) - 1) * size / rate
    k = np.arange(size // 2 + 1)[:, None]
    parts = np.minimum((k - edges[:-2]) / (edges[1:-1] - edges[:-2]), (edges[2:] - k) / (edges[2:] - edges[1:-1])).clip(0)
    loud = np.log(power @ parts + 1e-6)
    return ((loud - loud.mean()) / math.sqrt(loud.var() + 1e-6)).astype(np.float32)[..., None]


def speech():
    sets = ([], []), ([], [])
    for digit in range(10):
        for person in ("george", "jackson", "lucas", "nicolas", "theo", "yweweler"):
            for take in range(50):
                x, y = sets[take < 5]
                x.append(picture(folder / "speech" / f"{digit}_{person}_{take}.wav"))
                y.append(digit)
    return [(np.stack(x), np.array(y)) for x, y in sets]


if job == "clothes":
    (x, y), (exam_x, exam_y) = photos("train"), photos("t10k")
    channels, BATCH, DROP = [16, 32], 64, 0.0
else:
    (x, y), (exam_x, exam_y) = speech()
    channels, BATCH, DROP = [16, 32, 32], 32, 0.3

used, weights = 0, []


def layer(outputs, *shape):
    """Weights shaped (outputs, *shape) and a bias for each output."""
    global used
    inputs = math.prod(shape)
    n = inputs * outputs
    w = ((words(1, np.arange(used, used + n)) >> np.uint64(11)) / 2**53 * 2 - 1) * math.sqrt(3 / inputs)
    used += n + outputs
    weights.extend([w.reshape(outputs, *shape).astype(np.float32), np.zeros(outputs, np.float32)])


high, wide, deep = x.shape[1:]
for c in channels:
    layer(c, 3, 3, deep)
    high, wide, deep = high // 2, wide // 2, c
layer(10, high, wide, deep)

# Every epoch goes on shuffling the last one's order.
order, draws, orders = np.arange(len(x)).tolist(), 0, []
for _ in range(epochs):
    picks = words(2, np.arange(draws, draws + len(x) - 1)) % np.arange(len(x), 1, -1).astype(np.uint64)
    draws += len(x) - 1
    for j, pick in zip(range(len(x) - 1, 0, -1), picks.tolist()):
        order[j], order[pick] = order[pick], order[j]
    orders.append(np.array(order))
batches = [o[i:i + BATCH] for o in orders for i in range(0, len(x), BATCH)]
steps = len(batches)
warm = max(steps // 20, 1)
rates = [RATE * ((s + 1) / warm if s < warm else 0.55 + 0.45 * math.cos(s / steps * math.pi)) for s in range(steps)]


def report(ms, losses, right):
    """`losses` holds the summed loss of each batch."""
    last = sum(losses[-(steps // epochs):]) / len(x)
    print(f"ms={ms} size={sum(w.size for w in weights)} loss={last} accuracy={right}")
