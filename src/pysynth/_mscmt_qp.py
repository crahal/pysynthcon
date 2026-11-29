"""Checked numerical repair for a failed original MSCMT inner quadratic.

This process worker is invoked only after WNNLS reports failure. Its input
is exactly sqrt(V) times MSCMT's donor-minus-treated design, after MSCMT's
own scaling. Neither predictor weights nor the statistical objective change.
"""

import json
import sys
from pathlib import Path

import numpy as np

from ._optim import simplex_fit


def solve(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all():
        raise ValueError("MSCMT quadratic design must be a nonempty finite matrix")
    scale = float(np.max(np.abs(x)))
    p = x.shape[1]
    if scale == 0:
        return np.full(p, 1 / p), {"dual_gap": 0.0, "iterations": 0, "objective": 0.0}
    a = x / scale
    # A zero target makes this exactly MSCMT's supplied donor-minus-treated
    # quadratic. The common solver also checks the attainable improvement
    # between active donors, even when an unused donor dominates the scale.
    w, diagnostics = simplex_fit(a, np.zeros(len(a)), max_iter=100000, tol=1e-14)
    gap = diagnostics["scaled_optimality_gap"]
    if gap > 1e-8:
        raise RuntimeError(f"MSCMT inner quadratic repair has excessive KKT gap {gap:g}")
    # Report the objective in the original units after checking its scaled gap.
    residual = (a @ w) * scale
    rms = np.linalg.norm(residual / np.sqrt(len(residual)))
    objective = float(rms * rms)
    if not np.isfinite(objective):
        raise RuntimeError("MSCMT weighted residual objective exceeds floating-point range")
    return w, {"dual_gap": gap, "iterations": diagnostics["iterations"], "objective": objective}


if __name__ == "__main__":
    matrix = np.loadtxt(sys.argv[1], delimiter=",", ndmin=2)
    weights, diagnostics = solve(matrix)
    Path(sys.argv[2]).write_text(json.dumps({"weights": weights.tolist(), **diagnostics}))
