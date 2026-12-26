"""The same text, passages and starting weights that the Blood version of the small transformer uses."""
import math, sys
import numpy as np

D, HEADS, LAYERS, LONG, BATCH, RATE, DECAY = 64, 4, 2, 64, 16, 0.003, 0.01


def words(seed, k):
    z = np.uint64(seed) + (k.astype(np.uint64) + np.uint64(1)) * np.uint64(11400714819323198485)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(13787848793156543929)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(10723151780598845931)
    return z ^ (z >> np.uint64(31))


raw = np.frombuffer(open(sys.argv[1], "rb").read(), np.uint8)
steps = int(sys.argv[2])
letters, ids = np.unique(raw, return_inverse=True)
starts = (words(3, np.arange(steps * BATCH)) % np.uint64(len(ids) - LONG)).astype(np.int64).reshape(steps, BATCH, 1)
passages = ids[starts + np.arange(LONG + 1)].astype(np.int32)

wide = math.sqrt(3 / D)
quiet = wide / math.sqrt(2 * LAYERS)
used = 0


def table(rows, cols, limit=wide):
    global used
    n = rows * cols
    out = ((words(1, np.arange(used, used + n)) >> np.uint64(11)) / 2**53 * 2 - 1) * limit
    used += n
    return out.reshape(rows, cols).astype(np.float32)


weights = {"letters": table(len(letters), D)}
for l in range(LAYERS):
    weights[f"norm{l}"] = np.ones(D, np.float32)
    for name in "qkv":
        weights[f"{name}{l}"] = table(D, D)
    weights[f"o{l}"] = table(D, D, quiet)
    weights[f"norm2_{l}"] = np.ones(D, np.float32)
    weights[f"up{l}"], weights[f"gate{l}"] = table(D * 2, D), table(D * 2, D)
    weights[f"down{l}"] = table(D, D * 2, quiet)
weights["norm"], weights["scores"] = np.ones(D, np.float32), table(len(letters), D)

half = D // HEADS // 2
angle = np.arange(LONG)[:, None] * np.exp(-math.log(10000) * np.arange(half) / half)
COS, SIN = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
warm = max(steps // 20, 1)
rates = [RATE * ((s + 1) / warm if s < warm else 0.55 + 0.45 * math.cos(s / steps * math.pi)) for s in range(steps)]


def report(ms, losses):
    print(f"ms={ms} size={sum(w.size for w in weights.values())} first={losses[0]} last={losses[-1]}")
