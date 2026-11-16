"""Rondo: a learned in-loop scheduler for equality saturation.

Public entry points for reuse:

* :class:`rondo.egraph.EGraph` and :class:`rondo.egraph.Rule` — the engine
* :class:`rondo.env.EqSatEnv` — the constrained scheduling environment
* :class:`rondo.policy.ActorCritic` and :func:`rondo.ppo.train` — the trainer
* :mod:`rondo.baselines` — backoff, saturation, round-robin, UCB1, MCTS
"""

from rondo.egraph import EGraph, Rule
from rondo.env import EqSatEnv

__all__ = ["EGraph", "EqSatEnv", "Rule"]
__version__ = "1.0.0"
