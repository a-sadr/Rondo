#!/usr/bin/env python3
"""Short run of the same training command as ``experiments/run.py``.

No arguments, or ``--default`` alone, use a small built-in setting.
Any other flag overrides one field and leaves the rest of that setting:

    python3 experiments/run_smoke.py
    python3 experiments/run_smoke.py --default
    python3 experiments/run_smoke.py --total-steps 96
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from rondo.config import TrainConfig
from run import config_from_argv, execute


def smoke_config() -> TrainConfig:
    return TrainConfig(
        total_steps=12_000,
        workers=8,
        tmax=24,
        nmax=512,
        hidden=256,
        n_samples=8,
        k_extract=1,
        seed=0,
        log_every=20,
    )


def main() -> None:
    execute(config_from_argv(defaults=smoke_config()), ROOT / "results" / "smoke")


if __name__ == "__main__":
    main()
