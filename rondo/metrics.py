"""Quality, violation rates, and exact binomial confidence intervals."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.stats import beta

from rondo.env import EpisodeResult


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact central interval for a binomial proportion. ``k`` successes in ``n`` trials."""
    if n <= 0:
        return (0.0, 1.0)
    k = int(k)
    n = int(n)
    if k == 0:
        lo = 0.0
    else:
        lo = float(beta.ppf(alpha / 2.0, k, n - k + 1))
    if k == n:
        hi = 1.0
    else:
        hi = float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def reference_costs(results: list[EpisodeResult]) -> dict[str, float]:
    """Best cost any method achieved on each program, feasible or not.

    The reference is the best result among evaluated methods, including offline
    search. Infeasible runs can still have discovered a good expression before
    crossing the budget, so the reference is the minimum cost seen. Q is
    computed only on feasible runs.
    """
    best: dict[str, float] = {}
    for r in results:
        prev = best.get(r.program_id, float("inf"))
        best[r.program_id] = min(prev, r.Cstar, r.C0)
    return best


def quality(result: EpisodeResult, c_ref: float) -> float | None:
    """Fraction of the available improvement. ``None`` when the run is infeasible
    or when no method improved on ``C0`` (Q is undefined)."""
    if result.violated:
        return None
    denom = result.C0 - c_ref
    if denom <= 1e-6:
        return None
    return float(np.clip((result.C0 - result.Cstar) / denom, 0.0, 1.0))


def summarize(results: list[EpisodeResult], c_ref: dict[str, float] | None = None) -> dict:
    if c_ref is None:
        c_ref = reference_costs(results)
    by_method: dict[str, list[EpisodeResult]] = defaultdict(list)
    for r in results:
        by_method[r.method].append(r)
    out = {}
    for method, rows in by_method.items():
        qs = []
        gains = []
        ratios = []
        viol = 0
        for r in rows:
            if r.violated:
                viol += 1
            q = quality(r, c_ref.get(r.program_id, r.Cstar))
            if q is not None:
                qs.append(q)
            if not r.violated and r.C0 > 1e-6:
                gains.append(r.gain)
                ratios.append(r.Cstar / r.C0)
        q_arr = np.asarray(qs, dtype=np.float64) if qs else np.asarray([0.0])
        lo, hi = clopper_pearson(viol, len(rows))
        out[method] = {
            "n": len(rows),
            "n_scored": int(len(qs)),
            "Q": float(np.mean(q_arr)) if qs else float("nan"),
            "Q10": float(np.percentile(q_arr, 10)) if qs else float("nan"),
            "Q_std": float(np.std(q_arr)) if len(qs) > 1 else 0.0,
            "violation_rate": viol / max(1, len(rows)),
            "violation_count": viol,
            "violation_ci95": [lo, hi],
            "mean_gain": float(np.mean(gains)) if gains else float("nan"),
            "CT_over_C0": float(np.mean(ratios)) if ratios else float("nan"),
            "median_steps": float(np.median([r.steps for r in rows])),
            "median_peak": float(np.median([r.peak for r in rows])),
        }
    return out


def win_tie_loss(
    a: list[EpisodeResult],
    b: list[EpisodeResult],
    c_ref: dict[str, float],
    tie_eps: float = 0.01,
) -> dict:
    """Per-program comparison of method ``a`` against method ``b`` on shared ids."""
    qa = {}
    for r in a:
        q = quality(r, c_ref.get(r.program_id, r.Cstar))
        if q is not None:
            qa[r.program_id] = q
    qb = {}
    for r in b:
        q = quality(r, c_ref.get(r.program_id, r.Cstar))
        if q is not None:
            qb[r.program_id] = q
    wins = ties = losses = 0
    shared = sorted(set(qa) & set(qb))
    for pid in shared:
        delta = qa[pid] - qb[pid]
        if abs(delta) < tie_eps:
            ties += 1
        elif delta > 0:
            wins += 1
        else:
            losses += 1
    return {"wins": wins, "ties": ties, "losses": losses, "n": len(shared)}
