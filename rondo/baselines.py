"""Schedulers that share Rondo's action space, plus egg's backoff scheduler.

Backoff follows egg's ``BackoffScheduler``: a rule whose match count exceeds
``match_limit << times_banned`` is skipped for ``ban_length << times_banned``
iterations. The constructor defaults are egg's published defaults.
"""

from __future__ import annotations

import math

import numpy as np

from rondo.env import EqSatEnv
from rondo.rules import EFFORTS, GROUPS, N_ACTIONS, decode_action, encode_action

STOP = N_ACTIONS - 1


def scripted_action(env: EqSatEnv) -> int:
    """Expand little, unlock, then harvest. Never fires distributivity.

    Cancellation and identities run at full effort, re-association runs
    whenever it matches, and associativity or commutativity run at low effort
    only while the extracted cost has not yet moved.
    """
    p = env.pending
    # Re-association keeps matching after the cost has already fallen, and at
    # full effort that match set grows without bound. Stop once almost all of
    # the available gain is in hand, and never step into the last quarter of
    # the budget. A small early improvement must not stop the peel.
    gain = 0.0 if env.C0 <= 1e-8 else (env.C0 - env.Cstar) / env.C0
    if gain > 0.9 and env.since_improve >= 2:
        return STOP
    if env.peak > 0.75 * env.nmax:
        return STOP
    if p.get("cancellation", 0) > 0:
        return encode_action(GROUPS.index("cancellation"), 3)
    if p.get("identities", 0) > 0:
        return encode_action(GROUPS.index("identities"), 3)
    if p.get("reassoc", 0) > 0:
        return encode_action(GROUPS.index("reassoc"), 2)
    if gain < 0.9:
        if p.get("associativity", 0) > 0:
            return encode_action(GROUPS.index("associativity"), 0)
        if p.get("commutativity", 0) > 0:
            return encode_action(GROUPS.index("commutativity"), 0)
    return STOP


class RandomScheduler:
    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def reset(self) -> None:
        return None

    def act(self, env: EqSatEnv) -> int:
        legal = env.legal_actions()
        return int(legal[int(self.rng.integers(0, len(legal)))])


class RoundRobinScheduler:
    def __init__(self, effort_index: int = 1, patience: int = 3):
        self.effort_index = effort_index
        self.patience = patience
        self.cursor = 0

    def reset(self) -> None:
        self.cursor = 0

    def act(self, env: EqSatEnv) -> int:
        if env.since_improve >= self.patience and env.t > 2:
            return STOP
        if env.peak > 0.9 * env.nmax and env.since_improve >= 1:
            return STOP
        for _ in range(len(GROUPS)):
            idx = self.cursor % len(GROUPS)
            self.cursor += 1
            if env.pending.get(GROUPS[idx], 0) > 0:
                return encode_action(idx, self.effort_index)
        return STOP


class UCB1Scheduler:
    """Per-episode UCB1 over the flat action space.

    Stop is not given the unpulled-arm bonus, or the first decision after step
    0 would always be stop. It becomes eligible once every currently legal
    rewrite has been tried and recent rewards are zero.
    """

    def __init__(self):
        self.n = np.zeros(N_ACTIONS, dtype=np.float64)
        self.q = np.zeros(N_ACTIONS, dtype=np.float64)
        self.t = 0
        self.last = None

    def reset(self) -> None:
        self.n[:] = 0
        self.q[:] = 0
        self.t = 0
        self.last = None

    def act(self, env: EqSatEnv) -> int:
        # Infinite effort is excluded. One unpulled pull of it ends the episode.
        legal = []
        for action in env.legal_actions():
            if action == STOP:
                continue
            _group, effort = decode_action(action)
            if effort >= len(EFFORTS) - 1:
                continue
            legal.append(action)
        self.t += 1
        if not legal or (env.t > 1 and env.peak > 0.75 * env.nmax):
            self.last = None
            return STOP
        if (
            env.t > 2
            and env.since_improve >= 2
            and all(self.n[a] > 0 for a in legal)
            and max(self.q[a] for a in legal) <= 1e-8
        ):
            self.last = None
            return STOP
        best, best_s = legal[0], -1e18
        log_t = math.log(max(1, self.t))
        for a in legal:
            if self.n[a] == 0:
                score = 1e9
            else:
                score = self.q[a] + math.sqrt(2.0 * log_t / self.n[a])
            if score > best_s:
                best, best_s = a, score
        self.last = best
        return int(best)

    def observe(self, reward: float) -> None:
        if self.last is None:
            return
        self.n[self.last] += 1.0
        n = self.n[self.last]
        self.q[self.last] += (reward - self.q[self.last]) / n


class BackoffScheduler:
    def __init__(self, match_limit: int = 1000, ban_length: int = 5):
        self.match_limit = int(match_limit)
        self.ban_length = int(ban_length)
        self.stats: dict[str, dict] = {}

    def reset(self) -> None:
        self.stats = {}

    def step_rules(self, env: EqSatEnv) -> int:
        """Apply every rule egg would apply this iteration. Returns matches applied."""
        g = env.g
        assert g is not None
        iteration = env.t
        selected = []
        for rule in env.flat_rules:
            st = self.stats.setdefault(
                rule.name,
                {"banned_until": 0, "times_banned": 0, "times_applied": 0},
            )
            if iteration < st["banned_until"]:
                continue
            times_banned = int(st["times_banned"])
            # Guard the shift: a rule banned many times must not overflow.
            shift = min(times_banned, 16)
            threshold = self.match_limit << shift
            matches = g.match_rule(rule, cap=min(4096, threshold + 1))
            if len(matches) > threshold:
                ban = self.ban_length << shift
                st["times_banned"] = times_banned + 1
                st["banned_until"] = iteration + ban
                continue
            if matches:
                st["times_applied"] += 1
                selected.extend(matches)
        if selected:
            g.apply_matches(selected, len(selected))
        return len(selected)


def mcts_action(env: EqSatEnv, rollouts: int, depth: int, rng: np.random.Generator) -> int:
    """Lookahead over copied e-graphs. Score is normalized gain, 0 if infeasible."""
    legal = env.legal_actions()
    rewrites = [a for a in legal if a != STOP]
    if not rewrites:
        return STOP
    scores = {a: 0.0 for a in rewrites}
    counts = {a: 0 for a in rewrites}
    rollouts = max(len(rewrites), rollouts)
    for r in range(rollouts):
        first = rewrites[r % len(rewrites)]
        sim = env.clone()
        sim.step(first)
        for _ in range(depth - 1):
            if sim.done:
                break
            opts = [a for a in sim.legal_actions() if a != STOP]
            if not opts:
                break
            sim.step(int(opts[int(rng.integers(0, len(opts)))]))
        gain = 0.0 if sim.violated or sim.C0 <= 1e-8 else (sim.C0 - sim.Cstar) / sim.C0
        scores[first] += gain
        counts[first] += 1
    best = max(rewrites, key=lambda a: scores[a] / max(1, counts[a]))
    # Stop when no simulated action improves on the current cost and we have
    # already spent a few steps. Otherwise MCTS never selects the terminal action.
    best_gain = scores[best] / max(1, counts[best])
    if env.t > 2 and env.since_improve >= 2 and best_gain <= 1e-4:
        return STOP
    return int(best)


def oracle_action_beam(env: EqSatEnv, width: int, depth: int) -> int:
    """One ply of a beam search; the action is the first move of the best beam.

    The full offline oracle used as a reference reruns this greedily. Width and
    depth are caller arguments; the full setting is width 16 and depth 24.
    """
    legal = [a for a in env.legal_actions() if a != STOP]
    if not legal:
        return STOP
    # Each item: (score, first_action, env)
    beam = []
    for a in legal:
        sim = env.clone()
        sim.step(a)
        score = -1.0 if sim.violated else sim.gain
        beam.append((score, a, sim))
    beam.sort(key=lambda item: item[0], reverse=True)
    beam = beam[:width]
    for _ in range(depth - 1):
        nxt = []
        for score, first, sim in beam:
            if sim.done or sim.violated:
                nxt.append((score, first, sim))
                continue
            opts = [a for a in sim.legal_actions() if a != STOP]
            if not opts:
                nxt.append((sim.gain, first, sim))
                continue
            for a in opts:
                child = sim.clone()
                child.step(a)
                sc = -1.0 if child.violated else child.gain
                nxt.append((sc, first, child))
        nxt.sort(key=lambda item: item[0], reverse=True)
        beam = nxt[:width]
        if not beam:
            break
    best_score, best_action, _ = max(beam, key=lambda item: item[0])
    if env.t > 1 and best_score <= env.gain + 1e-6 and env.since_improve >= 1:
        return STOP
    return int(best_action)
