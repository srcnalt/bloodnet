"""The same data, starting weights and shuffling that the Blood version uses."""
import math, sys

M = (1 << 64) - 1


def word(seed, k):
    z = (seed + (k + 1) * 11400714819323198485) & M
    z = ((z ^ (z >> 30)) * 13787848793156543929) & M
    z = ((z ^ (z >> 27)) * 10723151780598845931) & M
    return z ^ (z >> 31)


def settings():
    path, epochs, *hidden = sys.argv[1:]
    return path, int(epochs), [64, *map(int, hidden), 10]


def load(path):
    rows = [line.split(",") for line in open(path)]
    x = [[float(v) for v in r[:-1]] for r in rows]
    y = [int(r[-1]) for r in rows]
    return x[:1500], y[:1500], x[1500:], y[1500:]


def start(sizes, seed=1):
    k, layers = 0, []
    for a, b in zip(sizes, sizes[1:]):
        limit = math.sqrt(6 / (a + b))
        w = []
        for _ in range(b):
            w.append([((word(seed, k + i) >> 11) / 2**53 * 2 - 1) * limit for i in range(a)])
            k += a
        layers.append(w)
    return layers


def orders(n, epochs, seed=1):
    """The shuffled order for every epoch, worked out before the clock starts."""
    order, k, out = list(range(n)), 0, []
    for _ in range(epochs):
        for j in range(n - 1, 0, -1):
            p = word(seed + 1, k) % (j + 1)
            k += 1
            order[j], order[p] = order[p], order[j]
        out.append(list(order))
    return out


def report(ms, loss, accuracy):
    print(f"ms={ms} loss={loss} accuracy={accuracy}")
