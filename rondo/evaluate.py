"""Run every scheduler on a program and collect an :class:`EpisodeResult`."""

from __future__ import annotations

import time

import numpy as np

from rondo.baselines import (
    STOP,
    BackoffScheduler,
    RandomScheduler,
    RoundRobinScheduler,
    UCB1Scheduler,
    mcts_action,
    oracle_action_beam,
    scripted_action,
)
from rondo.env import EpisodeResult, EqSatEnv
from rondo.policy import ActorCritic
from rondo.programs import Program
from rondo.rules import GROUPS, decode_action


def _result(env: EqSatEnv, method: str, actions: list[int], rewards: list[float], elapsed: float) -> EpisodeResult:
    assert env.program is not None
    return EpisodeResult(
        program_id=env.program.id,
        method=method,
        C0=float(env.C0),
        Cstar=float(env.Cstar),
        violated=bool(env.violated),
        steps=int(env.t),
        peak=int(env.peak),
        nmax=int(env.nmax),
        actions=actions,
        elapsed=elapsed,
        final_term=env.final_term_str(),
        family=env.program.family,
        rewards=rewards,
    )


def run_actions(method: str, program: Program, nmax: int, tmax: int, choose, env: EqSatEnv | None = None, on_reward=None, k_extract: int = 1) -> EpisodeResult:
    env = env or EqSatEnv(k_extract=k_extract)
    t0 = time.perf_counter()
    env.reset(program, nmax, tmax)
    actions: list[int] = []
    rewards: list[float] = []
    while not env.done:
        action = int(choose(env))
        actions.append(action)
        _obs, _mask, tr = env.step(action)
        rewards.append(tr.reward)
        if on_reward is not None:
            on_reward(tr.reward)
    return _result(env, method, actions, rewards, time.perf_counter() - t0)


def run_engine(method: str, program: Program, nmax: int, tmax: int, mutate, k_extract: int = 1) -> EpisodeResult:
    env = EqSatEnv(k_extract=k_extract)
    t0 = time.perf_counter()
    env.reset(program, nmax, tmax)
    rewards: list[float] = []
    while not env.done:
        tr = env.advance_engine(mutate)
        rewards.append(tr.reward)
    return _result(env, method, [], rewards, time.perf_counter() - t0)


def run_scripted(program: Program, nmax: int, tmax: int, k_extract: int = 1) -> EpisodeResult:
    return run_actions("scripted", program, nmax, tmax, scripted_action, k_extract=k_extract)


def run_random(program: Program, nmax: int, tmax: int, seed: int, k_extract: int = 1) -> EpisodeResult:
    sched = RandomScheduler(np.random.default_rng(seed))
    return run_actions("random", program, nmax, tmax, lambda env: sched.act(env), k_extract=k_extract)


def run_round_robin(program: Program, nmax: int, tmax: int, effort_index: int = 1, patience: int = 3, k_extract: int = 1) -> EpisodeResult:
    sched = RoundRobinScheduler(effort_index, patience)
    return run_actions("round-robin", program, nmax, tmax, lambda env: sched.act(env), k_extract=k_extract)


def run_ucb1(program: Program, nmax: int, tmax: int, k_extract: int = 1) -> EpisodeResult:
    sched = UCB1Scheduler()
    return run_actions(
        "UCB1",
        program,
        nmax,
        tmax,
        lambda env: sched.act(env),
        on_reward=sched.observe,
        k_extract=k_extract,
    )


def run_backoff(program: Program, nmax: int, tmax: int, match_limit: int = 1000, ban_length: int = 5, method: str = "backoff-def", k_extract: int = 1) -> EpisodeResult:
    sched = BackoffScheduler(match_limit, ban_length)

    def mutate(env: EqSatEnv) -> bool:
        applied = sched.step_rules(env)
        if applied > 0:
            return False
        waiting = any(st["banned_until"] > env.t for st in sched.stats.values())
        return not waiting

    return run_engine(method, program, nmax, tmax, mutate, k_extract=k_extract)


def run_saturate(program: Program, nmax: int, tmax: int, k_extract: int = 1) -> EpisodeResult:
    def mutate(env: EqSatEnv) -> bool:
        assert env.g is not None
        matches = []
        for rule in env.flat_rules:
            if len(matches) >= 4096:
                break
            matches.extend(env.g.match_rule(rule, cap=4096 - len(matches)))
        if not matches:
            return True
        before = env.g.n_nodes
        env.g.apply_matches(matches, len(matches))
        return env.g.n_nodes == before

    return run_engine("saturate", program, nmax, tmax, mutate, k_extract=k_extract)


def run_mcts(program: Program, nmax: int, tmax: int, rollouts: int, depth: int, seed: int, k_extract: int = 1) -> EpisodeResult:
    rng = np.random.default_rng(seed)

    def choose(env: EqSatEnv) -> int:
        return mcts_action(env, rollouts, depth, rng)

    return run_actions("MCTS", program, nmax, tmax, choose, k_extract=k_extract)


def run_oracle(program: Program, nmax: int, tmax: int, width: int, depth: int, k_extract: int = 1) -> EpisodeResult:
    def choose(env: EqSatEnv) -> int:
        return oracle_action_beam(env, width, depth)

    return run_actions("offline-oracle", program, nmax, tmax, choose, k_extract=k_extract)


def run_policy(
    policy: ActorCritic,
    program: Program,
    nmax: int,
    tmax: int,
    env_kwargs: dict | None = None,
    deterministic: bool = True,
    method: str = "rondo",
) -> EpisodeResult:
    env = EqSatEnv(**(env_kwargs or {}))

    def choose(env: EqSatEnv) -> int:
        action, _logp, _vr, _vc = policy.act(env.obs(), env.mask(), deterministic=deterministic)
        return action

    return run_actions(method, program, nmax, tmax, choose, env=env)


def action_histogram(actions: list[int]) -> dict[str, int]:
    hist: dict[str, int] = {}
    for a in actions:
        group, effort = decode_action(a)
        if group >= len(GROUPS):
            name = "stop"
        else:
            name = GROUPS[group]
        hist[name] = hist.get(name, 0) + 1
    return hist


def load_policy(path: str, device: str = "cpu") -> tuple[ActorCritic, dict]:
    import torch

    ckpt = torch.load(path, map_location=device, weights_only=False)
    policy = ActorCritic(ckpt["obs_dim"], hidden=ckpt["hidden"])
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()
    return policy, ckpt
