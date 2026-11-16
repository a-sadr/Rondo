"""Constrained POMDP environment for one equality-saturation episode.

The reward is the running-best potential. The cost critic is trained on the
hinge surrogate; the dual variable is updated from the violation indicator,
which the environment reports separately.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from rondo.egraph import EGraph
from rondo.programs import Program
from rondo.rules import (
    EFFORTS,
    GROUPS,
    N_ACTIONS,
    STOP_INDEX,
    decode_action,
    rules_by_group,
)

OPS = ("Add", "Sub", "Mul", "Div", "Const", "Var")
N_SOFT_FRAC = 0.8


def observation_dim(drop_identity: bool = False, drop_matches: bool = False) -> int:
    """3+2+3+3 topography/objective/kinematics/budget, plus engine and identity.

    The engine block is one log match-count per rule group plus the previous
    action. Identity is the operator histogram together with root depth, mean
    arity, and leaf fraction.
    """
    dim = 3 + 2 + 3 + 3 + 1  # last 1 = previous action
    dim += 0 if drop_matches else len(GROUPS)
    dim += 0 if drop_identity else (len(OPS) + 3)
    return dim


@dataclass
class Transition:
    obs: np.ndarray
    mask: np.ndarray
    action: int
    logp: float
    value_r: float
    value_c: float
    reward: float
    cost: float
    violation: float
    done: bool


@dataclass
class EpisodeResult:
    program_id: str
    method: str
    C0: float
    Cstar: float
    violated: bool
    steps: int
    peak: int
    nmax: int
    actions: list = field(default_factory=list)
    elapsed: float = 0.0
    final_term: str = ""
    family: str = ""
    rewards: list = field(default_factory=list)

    @property
    def gain(self) -> float:
        if self.C0 <= 1e-8:
            return 0.0
        return float(np.clip((self.C0 - self.Cstar) / self.C0, 0.0, 1.0))


class EqSatEnv:
    def __init__(
        self,
        k_extract: int = 1,
        extract_passes: int = 16,
        final_passes: int = 32,
        drop_identity: bool = False,
        drop_matches: bool = False,
        rules=None,
    ):
        self.k_extract = k_extract
        self.extract_passes = extract_passes
        self.final_passes = final_passes
        self.drop_identity = drop_identity
        self.drop_matches = drop_matches
        self.grouped = rules_by_group(rules)
        self.flat_rules = [r for g in GROUPS for r in self.grouped[g]]
        self.obs_dim = observation_dim(drop_identity, drop_matches)
        self.g: EGraph | None = None
        self.program: Program | None = None
        self.nmax = 1
        self.tmax = 1
        self.t = 0
        self.C0 = 1.0
        self.Cstar = 1.0
        self.cost = 1.0
        self.peak = 0
        self.violated = False
        self.done = False
        self.prev_action = 0
        self.since_improve = 0
        self.pending: dict[str, int] = {}
        self._cache: dict[str, list] = {}
        self.hist: list[tuple[float, float, float]] = []
        self.last_reward = 0.0
        self.last_cost = 0.0
        self.last_violation = 0.0

    def clone(self) -> "EqSatEnv":
        return copy.deepcopy(self)

    def reset(self, program: Program, nmax: int, tmax: int) -> tuple[np.ndarray, np.ndarray]:
        self.program = program
        self.nmax = int(nmax)
        self.tmax = int(tmax)
        self.g = EGraph(program.n_samples)
        self.g.root = self.g.add_term(program.term, program.samples)
        self.g.node_budget = int(nmax)
        self.g.rebuild()
        self.t = 0
        self.peak = self.g.peak_nodes
        self.violated = self.peak > self.nmax
        self.done = self.violated
        self.prev_action = 0
        self.since_improve = 0
        self._refresh_matches()
        self.cost = self._extract(self.extract_passes)
        self.C0 = max(self.cost, 0.0)
        self.Cstar = self.C0
        self.Cstar_loop = self.C0
        self.hist = [(float(self.g.n_nodes), float(self.g.n_classes), float(self.Cstar))]
        self.last_reward = 0.0
        self.last_cost = 0.0
        self.last_violation = 0.0
        return self.obs(), self.mask()

    def _extract(self, passes: int) -> float:
        cost, _ = self.g.extract(passes=passes)
        if not np.isfinite(cost):
            return 24.0
        return float(cost)

    def _refresh_matches(self) -> None:
        assert self.g is not None
        self._cache = {}
        self.pending = {}
        for name, rules in self.grouped.items():
            matches = self.g._matches_for(rules, cap=4096)
            self._cache[name] = matches
            self.pending[name] = len(matches)

    def mask(self) -> np.ndarray:
        """Boolean mask over the group head, including stop at the last index."""
        m = np.zeros(len(GROUPS) + 1, dtype=np.bool_)
        if self.done:
            return m
        for i, name in enumerate(GROUPS):
            m[i] = self.pending.get(name, 0) > 0
        stop_ok = self.t > 0
        if not m.any():
            stop_ok = True
        m[STOP_INDEX] = stop_ok
        return m

    def legal_actions(self) -> list[int]:
        m = self.mask()
        acts = []
        for g in range(len(GROUPS)):
            if m[g]:
                for e in range(len(EFFORTS)):
                    acts.append(g * len(EFFORTS) + e)
        if m[STOP_INDEX]:
            acts.append(N_ACTIONS - 1)
        return acts

    def obs(self) -> np.ndarray:
        assert self.g is not None
        n = float(self.g.n_nodes)
        m = float(max(1, self.g.n_classes))
        nmax = float(self.nmax)
        c0 = max(float(self.C0), 1e-6)
        if len(self.hist) >= 3:
            n2, m2, c2 = self.hist[-3]
        else:
            n2, m2, c2 = self.hist[0]
        feats = [
            n / nmax,
            m / nmax,
            n / m,
            self.cost / c0,
            self.Cstar / c0,
            (n - n2) / nmax,
            (m - m2) / nmax,
            (c2 - self.Cstar) / c0,
            self.peak / nmax,
            max(0.0, 1.0 - n / nmax),
            (self.tmax - self.t) / float(self.tmax),
        ]
        if not self.drop_matches:
            for name in GROUPS:
                feats.append(np.log1p(self.pending.get(name, 0)) / np.log1p(nmax))
        feats.append(self.prev_action / float(N_ACTIONS - 1))
        if not self.drop_identity:
            sf = self.g.structural_features()
            for op in OPS:
                feats.append(sf["hist"].get(op, 0.0))
            feats.append(sf["root_depth"] / 32.0)
            feats.append(sf["mean_arity"] / 2.0)
            feats.append(sf["leaf_fraction"])
        arr = np.asarray(feats, dtype=np.float32)
        return np.nan_to_num(arr, nan=0.0, posinf=5.0, neginf=-5.0)

    def step(self, action: int) -> tuple[np.ndarray, np.ndarray, Transition]:
        if self.done:
            raise RuntimeError("step on a finished episode")
        assert self.g is not None
        cstar_before = self.Cstar
        group, effort = decode_action(int(action))
        if group != STOP_INDEX:
            name = GROUPS[group]
            matches = self._cache.get(name, [])
            pending = len(matches)
            rho = EFFORTS[effort]
            if pending == 0:
                limit = 0
            elif rho == float("inf"):
                limit = pending
            else:
                limit = min(pending, max(1, int(np.ceil(float(rho) * pending))))
            if limit:
                self.g.apply_matches(matches, limit)
            self.peak = max(self.peak, self.g.peak_nodes)
        self.prev_action = int(action)
        obs, mask, tr = self._account(cstar_before, stop=group == STOP_INDEX)
        tr.action = int(action)
        return obs, mask, tr

    def _account(self, cstar_before: float, stop: bool) -> tuple[np.ndarray, np.ndarray, Transition]:
        """Update reward, hinge cost and the violation indicator after a step."""
        assert self.g is not None
        self.peak = max(self.peak, self.g.peak_nodes)
        self.t += 1
        self._refresh_matches()
        extract_now = self.t % self.k_extract == 0 or stop or self.t >= self.tmax
        if extract_now:
            self.cost = self._extract(self.extract_passes)
            if self.cost < self.Cstar - 1e-9:
                self.Cstar = self.cost
                self.since_improve = 0
            else:
                self.since_improve += 1
        else:
            self.since_improve += 1
        # Non-negative shaped reward, positive only when C* falls.
        reward = float(max(0.0, (cstar_before - self.Cstar) / max(self.C0, 1e-6)))
        n = self.g.n_nodes
        hinge = float(max(0.0, (n - N_SOFT_FRAC * self.nmax) / float(self.nmax)))
        crossed = (not self.violated) and self.peak > self.nmax
        if crossed:
            self.violated = True
        if stop or self.t >= self.tmax or self.violated:
            self.done = True
        if self.done:
            # In-loop C* is what the shaped reward telescopes to.
            # The higher-quality extractor can only improve the reported cost.
            self.Cstar_loop = float(self.Cstar)
            final, choice = self.g.extract(passes=self.final_passes)
            if np.isfinite(final) and final < self.Cstar - 1e-9:
                self.Cstar = float(final)
                self.cost = float(final)
            self._final_choice = choice
        self.hist.append((float(self.g.n_nodes), float(self.g.n_classes), float(self.Cstar)))
        self.last_reward = reward
        self.last_cost = hinge
        self.last_violation = 1.0 if crossed else 0.0
        obs = self.obs()
        mask = self.mask()
        tr = Transition(
            obs=obs,
            mask=mask,
            action=-1,
            logp=0.0,
            value_r=0.0,
            value_c=0.0,
            reward=reward,
            cost=hinge,
            violation=self.last_violation,
            done=self.done,
        )
        return obs, mask, tr

    def advance_engine(self, mutate) -> Transition:
        """Let an external scheduler mutate ``self.g``, then do one accounting step.

        ``mutate`` is called with the env and returns whether it chose to stop.
        """
        if self.done:
            raise RuntimeError("step on a finished episode")
        cstar_before = self.Cstar
        stop = bool(mutate(self))
        _obs, _mask, tr = self._account(cstar_before, stop=stop)
        return tr

    def final_term_str(self) -> str:
        choice = getattr(self, "_final_choice", None)
        if not choice or self.g is None:
            return ""
        term = self.g.term_from_choice(choice)
        if term is None:
            return ""
        text = term.pretty()
        return text if len(text) < 240 else text[:237] + "..."
