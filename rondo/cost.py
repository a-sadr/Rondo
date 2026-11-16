"""Bits-of-error cost and the structural costs used by extraction checks.

The scheduling objective uses average float32 bits of error against the
expression's float64 semantics. Float64 is exact for the magnitudes used here
(powers of two plus small integer-scale terms). Lower is better.
"""

from __future__ import annotations

import numpy as np

# Float32 has a 23-bit explicit significand. An error of one ulp is about
# 2^(-23) relative, which this metric reports as ~0 bits wrong.
FLOAT32_MANTISSA = 23.0
MAX_BITS = 24.0


def bits_error(approx, exact) -> float:
    """Mean bits of float32 error. NaN and Inf count as ``MAX_BITS``."""
    a = np.asarray(approx, dtype=np.float64)
    e = np.asarray(exact, dtype=np.float64)
    if a.shape != e.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {e.shape}")
    bad = ~np.isfinite(a) | ~np.isfinite(e)
    denom = np.maximum(np.abs(e), 1e-30)
    rel = np.abs(a - e) / denom
    with np.errstate(divide="ignore"):
        bits = np.log2(np.maximum(rel, 1e-30)) + FLOAT32_MANTISSA
    bits = np.clip(bits, 0.0, MAX_BITS)
    zero = np.abs(e) <= 1e-30
    both = zero & (np.abs(a) <= 1e-8)
    abs_bits = np.clip(np.log2(np.maximum(np.abs(a), 1e-30)) + FLOAT32_MANTISSA, 0.0, MAX_BITS)
    bits = np.where(both, 0.0, np.where(zero, abs_bits, bits))
    bits = np.where(bad, MAX_BITS, bits)
    if bits.size == 0:
        return 0.0
    return float(bits.mean())


def tree_cost_of_selection(node_count_along_tree: int) -> int:
    return node_count_along_tree
