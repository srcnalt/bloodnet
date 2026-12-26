"""Writes scikit-learn's bundled handwritten digits to digits.csv (64 pixels from 0 to 1, then the label)."""
import pathlib
from sklearn.datasets import load_digits

d = load_digits()
with open(pathlib.Path(__file__).parent / "digits.csv", "w", newline="\n") as f:
    for row, label in zip(d.data / 16.0, d.target):
        f.write(",".join(f"{v:g}" for v in row) + f",{label}\n")
