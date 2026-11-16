"""Small matplotlib figures for scheduler comparisons."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def bar_comparison(summary: dict, order: list[str], path: Path) -> None:
    labels = [m for m in order if m in summary]
    if not labels:
        return
    q = [summary[m]["Q"] for m in labels]
    viol = [100.0 * summary[m]["violation_rate"] for m in labels]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    colors = ["#1f4e79" if m == "rondo" else "#7f8c9b" for m in labels]
    axes[0].barh(labels[::-1], q[::-1], color=colors[::-1])
    axes[0].set_xlabel("Q  (fraction of best-known gain)")
    axes[0].set_xlim(0, 1.05)
    axes[1].barh(labels[::-1], viol[::-1], color=colors[::-1])
    axes[1].axvline(2.0, color="#c0392b", ls="--", lw=1, label="d = 2%")
    axes[1].set_xlabel("budget violations (%)")
    axes[1].legend(frameon=False)
    fig.suptitle("Rondo against the schedulers that share its engine")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def frontier_plot(rows: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for method, style in (
        ("rondo", dict(color="#1f4e79", lw=2.2)),
        ("backoff-tuned", dict(color="#d35400", lw=1.6, ls="--")),
        ("scripted", dict(color="#1e8449", lw=1.4, ls=":")),
        ("saturate", dict(color="#7f8c9b", lw=1.2, ls=":")),
    ):
        pts = [r for r in rows if r["method"] == method]
        pts.sort(key=lambda r: r["nmax"])
        if not pts:
            continue
        xs = [r["nmax"] for r in pts]
        axes[0].plot(xs, [r["mean_gain"] for r in pts], marker="o", label=method, **style)
        axes[1].plot(xs, [100 * r["violation_rate"] for r in pts], marker="o", label=method, **style)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("peak e-node budget")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("normalized gain")
    axes[0].set_ylim(-0.05, 1.05)
    axes[1].set_ylabel("violations (%)")
    axes[1].axhline(2.0, color="#c0392b", ls="--", lw=1)
    fig.suptitle("Memory–quality frontier (one policy, several budgets)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def robust_plot(rows: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for method, style in (
        ("rondo", dict(color="#1f4e79", lw=2.2)),
        ("backoff-tuned", dict(color="#d35400", lw=1.6, ls="--")),
        ("scripted", dict(color="#1e8449", lw=1.4, ls=":")),
    ):
        pts = [r for r in rows if r["method"] == method]
        pts.sort(key=lambda r: r["depth"])
        if not pts:
            continue
        xs = [r["depth"] for r in pts]
        axes[0].plot(xs, [100 * r["violation_rate"] for r in pts], marker="o", label=method, **style)
        axes[1].plot(xs, [r["mean_gain"] for r in pts], marker="o", label=method, **style)
    axes[0].set_ylabel("violations (%)")
    axes[0].axhline(2.0, color="#c0392b", ls="--", lw=1)
    axes[1].set_ylabel("normalized gain")
    axes[1].set_ylim(-0.05, 1.05)
    for ax in axes:
        ax.set_xlabel("mutation depth")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Held-out programs after semantics-preserving mutation")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_all(summary, order, frontier, robust, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    bar_comparison(summary, order, directory / "main.png")
    frontier_plot(frontier, directory / "frontier.png")
    robust_plot(robust, directory / "robust.png")
