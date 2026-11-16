"""Training and evaluation settings.

``TrainConfig`` and ``EvalConfig`` default to the full run:
:math:`4.2\\times 10^6` environment steps, :math:`E=32` workers,
:math:`T_{max}=48`, :math:`N_{max}=2^{20}`, :math:`d=0.02`, extraction every
:math:`k=4` steps, five seeds, and budgets from :math:`2^{16}` to
:math:`2^{22}`.

``quick_profile`` is the same code at a smaller budget and step count.

PPO epochs, minibatch size, entropy coefficient, MCTS depth, and the backoff
grid are set below.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


# --- default training scale --------------------------------------------------

# Full training run: 4.2e6 environment steps.
PAPER_TOTAL_STEPS = 4_200_000
PAPER_WORKERS = 32
PAPER_TMAX = 48
PAPER_NMAX = 2**20
PAPER_D = 0.02
PAPER_GAMMA = 1.0
PAPER_GAE_LAMBDA = 0.95
PAPER_CLIP = 0.2
PAPER_LR = 3e-4
PAPER_LR_LAMBDA = 5e-2
PAPER_HIDDEN = 256
# Running-best potential is evaluated every k=4 steps.
PAPER_K_EXTRACT = 4
# Hinge threshold N_soft = 0.8 N_max.
PAPER_N_SOFT = 0.8

PAPER_SEEDS = (0, 1, 2, 3, 4)
# Inclusive sweep from 2^16 through 2^22.
PAPER_BUDGETS = tuple(2**k for k in range(16, 23))
PAPER_MCTS_ROLLOUTS = 64
PAPER_ORACLE_WIDTH = 16
PAPER_ORACLE_DEPTH = 24

# egg BackoffScheduler defaults. backoff-def uses this pair.
EGG_MATCH_LIMIT = 1000
EGG_BAN_LENGTH = 5

# Recorded comparison numbers, five-seed means.
PAPER_TABLE = {
    "saturate": {"Q": 0.58, "Q10": 0.02, "violation": 0.387, "CT_over_C0": 0.767},
    "backoff-def": {"Q": 0.66, "Q10": 0.18, "violation": 0.196, "CT_over_C0": 0.735},
    "round-robin": {"Q": 0.77, "Q10": 0.33, "violation": 0.089, "CT_over_C0": 0.690},
    "random": {"Q": 0.61, "Q10": 0.14, "violation": 0.034, "CT_over_C0": 0.755},
    "backoff-tuned": {"Q": 0.83, "Q10": 0.41, "violation": 0.057, "CT_over_C0": 0.666},
    "UCB1": {"Q": 0.85, "Q10": 0.44, "violation": 0.046, "CT_over_C0": 0.658},
    "MCTS": {"Q": 0.88, "Q10": 0.55, "violation": 0.031, "CT_over_C0": 0.646},
    "rondo": {"Q": 0.94, "Q10": 0.71, "violation": 0.014, "CT_over_C0": 0.622},
    "offline-oracle": {"Q": 0.98, "Q10": 0.86, "violation": 0.006, "CT_over_C0": 0.606},
}

# Memory–quality frontier: at N_max = 2^18, Rondo's gain exceeds tuned backoff at 2^20.
PAPER_FRONTIER_NOTE = {
    "rondo_at_2_18": 0.85,
    "backoff_tuned_at_2_20": 0.83,
    "memory_factor": 4,
}
# Robustness subsection, mutation depth 10.
PAPER_ROBUST_DEPTH10 = {
    "depth": 10,
    "rondo_Q": 0.74,
    "rondo_violation": 0.036,
    "backoff_tuned_Q": 0.35,
    "backoff_tuned_violation": 0.517,
    "without_curriculum_violation": 0.173,
}


# --- local training settings ------------------------------------------------

PPO_EPOCHS = 4
PPO_MINIBATCH = 128
PPO_ENTROPY = 0.01
PPO_VALUE_COEF = 0.5
PPO_MAX_GRAD_NORM = 0.5
# Search horizon for MCTS. Rollouts default to 64.
PAPER_MCTS_DEPTH = 4
# Backoff sweep: best feasible match-limit and ban-length. Includes egg's
# published default.
PAPER_BACKOFF_LIMITS = (8, 16, 32, 64, 128, 256, 1000)
PAPER_BACKOFF_BANS = (1, 2, 4, 5)
PAPER_ROBIN_EFFORTS = (0, 1, 2)
PAPER_ROBIN_PATIENCE = (2, 4)
# Robustness curve. Depth 10 is the far point; intermediate depths fill it in.
PAPER_MUTATION_DEPTHS = (0, 2, 4, 6, 8, 10)


@dataclass
class TrainConfig:
    total_steps: int = PAPER_TOTAL_STEPS
    workers: int = PAPER_WORKERS
    tmax: int = PAPER_TMAX
    nmax: int = PAPER_NMAX
    d: float = PAPER_D
    gamma: float = PAPER_GAMMA
    gae_lambda: float = PAPER_GAE_LAMBDA
    clip: float = PAPER_CLIP
    lr: float = PAPER_LR
    lr_lambda: float = PAPER_LR_LAMBDA
    hidden: int = PAPER_HIDDEN
    k_extract: int = PAPER_K_EXTRACT
    epochs: int = PPO_EPOCHS
    minibatch: int = PPO_MINIBATCH
    entropy_coef: float = PPO_ENTROPY
    value_coef: float = PPO_VALUE_COEF
    max_grad_norm: float = PPO_MAX_GRAD_NORM
    seed: int = 0
    # lagrangian | folded | penalty. ``folded`` and ``penalty`` are the
    # other ways to enforce the budget.
    objective: str = "lagrangian"
    penalty_weight: float = 0.0
    fixed_lambda: float | None = None
    drop_identity: bool = False
    drop_matches: bool = False
    n_samples: int = 8
    log_every: int = 10

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EvalConfig:
    nmax: int = PAPER_NMAX
    tmax: int = PAPER_TMAX
    n_samples: int = 8
    seeds: tuple = field(default_factory=lambda: PAPER_SEEDS)
    budgets: tuple = field(default_factory=lambda: PAPER_BUDGETS)
    mcts_rollouts: int = PAPER_MCTS_ROLLOUTS
    mcts_depth: int = PAPER_MCTS_DEPTH
    oracle_width: int = PAPER_ORACLE_WIDTH
    oracle_depth: int = PAPER_ORACLE_DEPTH
    tie_eps: float = 0.01
    k_extract: int = PAPER_K_EXTRACT
    mutation_depths: tuple = field(default_factory=lambda: PAPER_MUTATION_DEPTHS)
    random_repeats: int = len(PAPER_SEEDS)
    backoff_match_limit: int = EGG_MATCH_LIMIT
    backoff_ban_length: int = EGG_BAN_LENGTH
    backoff_limits: tuple = field(default_factory=lambda: PAPER_BACKOFF_LIMITS)
    backoff_bans: tuple = field(default_factory=lambda: PAPER_BACKOFF_BANS)
    robin_efforts: tuple = field(default_factory=lambda: PAPER_ROBIN_EFFORTS)
    robin_patience: tuple = field(default_factory=lambda: PAPER_ROBIN_PATIENCE)


@dataclass(frozen=True)
class RunProfile:
    """One complete training and evaluation configuration."""

    name: str
    total_steps: int
    workers: int
    tmax: int
    nmax: int
    hidden: int
    k_extract: int
    seeds: tuple
    n_samples: int
    budgets: tuple
    mcts_rollouts: int
    mcts_depth: int
    random_repeats: int
    mutation_depths: tuple
    backoff_match_limit: int
    backoff_ban_length: int
    backoff_limits: tuple
    backoff_bans: tuple
    robin_efforts: tuple
    robin_patience: tuple
    # True when this profile uses the full default configuration.
    manuscript: bool


def paper_profile() -> RunProfile:
    """Full default configuration: five seeds, 4.2e6 steps, N_max=2**20."""
    ev = EvalConfig()
    tr = TrainConfig()
    return RunProfile(
        name="paper",
        total_steps=tr.total_steps,
        workers=tr.workers,
        tmax=tr.tmax,
        nmax=tr.nmax,
        hidden=tr.hidden,
        k_extract=tr.k_extract,
        seeds=tuple(ev.seeds),
        n_samples=tr.n_samples,
        budgets=tuple(ev.budgets),
        mcts_rollouts=ev.mcts_rollouts,
        mcts_depth=ev.mcts_depth,
        random_repeats=ev.random_repeats,
        mutation_depths=tuple(ev.mutation_depths),
        backoff_match_limit=ev.backoff_match_limit,
        backoff_ban_length=ev.backoff_ban_length,
        backoff_limits=tuple(ev.backoff_limits),
        backoff_bans=tuple(ev.backoff_bans),
        robin_efforts=tuple(ev.robin_efforts),
        robin_patience=tuple(ev.robin_patience),
        manuscript=True,
    )


def quick_profile() -> RunProfile:
    """Same pipeline as :func:`paper_profile`, with a smaller budget and fewer steps."""
    return RunProfile(
        name="quick",
        total_steps=12_000,
        workers=8,
        tmax=24,
        nmax=512,
        hidden=PAPER_HIDDEN,
        k_extract=1,
        seeds=(0,),
        n_samples=8,
        budgets=(128, 256, 512, 1024, 2048),
        mcts_rollouts=4,
        mcts_depth=3,
        random_repeats=3,
        mutation_depths=(0, 2, 4, 6),
        backoff_match_limit=EGG_MATCH_LIMIT,
        backoff_ban_length=EGG_BAN_LENGTH,
        backoff_limits=(8, 16, 32, 64, 128, EGG_MATCH_LIMIT),
        backoff_bans=(1, 2, 4, EGG_BAN_LENGTH),
        robin_efforts=PAPER_ROBIN_EFFORTS,
        robin_patience=PAPER_ROBIN_PATIENCE,
        manuscript=False,
    )


def get_profile(name: str) -> RunProfile:
    if name == "paper":
        return paper_profile()
    if name == "quick":
        return quick_profile()
    raise ValueError(f"unknown profile {name!r}; expected 'paper' or 'quick'")
