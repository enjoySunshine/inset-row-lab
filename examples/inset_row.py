import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DEV", "PYTHON")

from tinygrad import Tensor

def fmt(v):
    fv = float(v)
    if fv != fv:
        return "nan"
    if fv == 0.0:
        return "0.000000"
    return f"{fv:.6f}"

def show(tag, vals, shift):
    x = Tensor(vals)
    y = x.roll(shift, 0)
    y.sum().backward()
    print(tag, "y", " ".join(fmt(v) for v in y.tolist()), "g", " ".join(fmt(v) for v in x.grad.tolist()), "dtype", y.dtype, "n", len(vals))

if __name__ == "__main__":
    show("right", [1.0, 2.0, 3.0, 4.0], 1)
    show("left", [1.0, 2.0, 3.0, 4.0], -1)
    show("stay", [1.0, 2.0, 3.0, 4.0], 0)
    show("full", [1.0, 2.0, 3.0, 4.0], 4)
    show("pair", [5.0, -2.0], 1)
    show("one", [7.0], 1)
