#!/usr/bin/env python3
"""Train from TrainConfig and print the policy next to saturation and backoff.

With no arguments, or with ``--default``, every field is the TrainConfig
default. Any field can be overridden with a flag of the same name:

    python3 experiments/run.py
    python3 experiments/run.py --default
    python3 experiments/run.py --total-steps 6000 --workers 4 --nmax 512 --tmax 24
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rondo.config import EGG_BAN_LENGTH, EGG_MATCH_LIMIT, TrainConfig
from rondo.evaluate import run_backoff, run_policy, run_saturate
from rondo.ppo import train
from rondo.programs import eval_suite


def _mean(rows) -> tuple[float, float]:
    viol = float(np.mean([r.violated for r in rows])) if rows else 1.0
    gains = [r.gain for r in rows if not r.violated and r.C0 > 1e-6]
    return viol, float(np.mean(gains)) if gains else 0.0


def _add_field(parser: argparse.ArgumentParser, name: str, default) -> None:
    flag = "--" + name.replace("_", "-")
    help_text = f"TrainConfig.{name} (default: {default})"
    if isinstance(default, bool):
        action = "store_false" if default else "store_true"
        parser.add_argument(flag, dest=name, action=action, help=help_text)
        return
    if default is None:
        parser.add_argument(flag, dest=name, type=float, default=None, help=help_text)
        return
    if name == "objective":
        parser.add_argument(
            flag,
            dest=name,
            default=default,
            choices=("lagrangian", "folded", "penalty"),
            help=help_text,
        )
        return
    parser.add_argument(flag, dest=name, type=type(default), default=default, help=help_text)


def config_from_argv(argv: list[str] | None = None, defaults: TrainConfig | None = None) -> TrainConfig:
    """Build a TrainConfig from flags. Missing flags keep ``defaults``."""
    defaults = defaults or TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--default",
        action="store_true",
        help="Use the built-in settings unchanged. Same as passing no other flags.",
    )
    for field in fields(TrainConfig):
        _add_field(parser, field.name, getattr(defaults, field.name))
    args = parser.parse_args(argv)
    if args.default:
        chosen = [a for a in (argv if argv is not None else sys.argv[1:]) if a.startswith("--") and a != "--default"]
        if chosen:
            parser.error("--default uses the built-in settings unchanged; remove " + " ".join(chosen))
        return defaults
    values = {field.name: getattr(args, field.name) for field in fields(TrainConfig)}
    return TrainConfig(**values)


def execute(cfg: TrainConfig, out_dir: Path | None = None) -> None:
    programs = eval_suite(n_samples=cfg.n_samples, seed=10_000)
    out_dir = out_dir or (ROOT / "results")
    print(
        f"TrainConfig total_steps={cfg.total_steps} workers={cfg.workers} "
        f"tmax={cfg.tmax} nmax={cfg.nmax} seed={cfg.seed} objective={cfg.objective}",
        flush=True,
    )
    info = train(cfg, out_dir)
    policy = info["policy"]
    policy.eval()
    env_kwargs = {"k_extract": cfg.k_extract}
    rows = {
        "rondo": [run_policy(policy, p, cfg.nmax, cfg.tmax, env_kwargs=env_kwargs) for p in programs],
        "backoff-def": [
            run_backoff(p, cfg.nmax, cfg.tmax, EGG_MATCH_LIMIT, EGG_BAN_LENGTH, k_extract=cfg.k_extract)
            for p in programs
        ],
        "saturate": [run_saturate(p, cfg.nmax, cfg.tmax, k_extract=cfg.k_extract) for p in programs],
    }
    print(f"\n{'method':<16} {'violation':>10} {'gain':>8}")
    for name, result in rows.items():
        viol, gain = _mean(result)
        print(f"{name:<16} {viol:10.3f} {gain:8.3f}")
    print(f"\nresult: {info['checkpoint']}")


def main() -> None:
    execute(config_from_argv())


if __name__ == "__main__":
    main()
