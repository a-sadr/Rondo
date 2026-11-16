"""PPO-Lagrangian training.

The combined advantage is ``(A_R - λ A_C) / (1+λ)``. ``λ`` is updated from the
empirical violation rate, not from the hinge. Folding ``λ c`` into the scalar
reward and a fixed growth penalty are available as ablations; both can
collapse the schedule onto one regime.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from rondo.config import TrainConfig
from rondo.env import EqSatEnv, Transition
from rondo.policy import ActorCritic, gae
from rondo.programs import Program, sample_train


def _set_seeds(seed: int) -> np.random.Generator:
    np.random.seed(seed)
    torch.manual_seed(seed)
    return np.random.default_rng(seed)


def collect_episode(env: EqSatEnv, policy: ActorCritic, program: Program, cfg: TrainConfig, deterministic: bool = False):
    obs, mask = env.reset(program, cfg.nmax, cfg.tmax)
    transitions: list[Transition] = []
    values_r = []
    values_c = []
    while not env.done:
        action, logp, vr, vc = policy.act(obs, mask, deterministic=deterministic)
        _obs, _mask, tr = env.step(action)
        # Store the observation the action was conditioned on.
        tr.obs = np.asarray(obs, dtype=np.float32)
        tr.mask = np.asarray(mask, dtype=np.bool_)
        tr.logp = logp
        tr.value_r = vr
        tr.value_c = vc
        transitions.append(tr)
        values_r.append(vr)
        values_c.append(vc)
        obs, mask = _obs, _mask
        if env.t > cfg.tmax + 2:
            break
    return transitions, np.asarray(values_r, dtype=np.float64), np.asarray(values_c, dtype=np.float64)


def _advantages(transitions, values_r, values_c, cfg: TrainConfig, lam: float):
    rewards = np.asarray([t.reward for t in transitions], dtype=np.float64)
    costs = np.asarray([t.cost for t in transitions], dtype=np.float64)
    if cfg.objective == "penalty":
        rewards = rewards - cfg.penalty_weight * costs
        costs = np.zeros_like(costs)
    vr = np.concatenate([values_r, np.zeros(1)])
    vc = np.concatenate([values_c, np.zeros(1)])
    adv_r, ret_r = gae(rewards, vr, cfg.gamma, cfg.gae_lambda)
    adv_c, ret_c = gae(costs, vc, cfg.gamma, cfg.gae_lambda)
    return adv_r, ret_r, adv_c, ret_c


def collect_episode_records(env, policy, program, cfg: TrainConfig):
    """Like ``collect_episode`` but also returns peak-growth penalties."""
    obs, mask = env.reset(program, cfg.nmax, cfg.tmax)
    rows = []
    while not env.done:
        peak_before = env.peak
        action, logp, vr, vc = policy.act(obs, mask, deterministic=False)
        _obs, _mask, tr = env.step(action)
        tr.obs = np.asarray(obs, dtype=np.float32)
        tr.mask = np.asarray(mask, dtype=np.bool_)
        tr.logp = logp
        tr.value_r = vr
        tr.value_c = vc
        growth = max(0.0, env.peak - peak_before) / float(cfg.nmax)
        rows.append((tr, growth))
        obs, mask = _obs, _mask
        if env.t > cfg.tmax + 2:
            break
    return rows


def _batch_advantages(episodes, cfg: TrainConfig, lam: float):
    """episodes: list of list[(transition, growth)]."""
    advs = []
    pack = []
    for rows in episodes:
        trs = [r[0] for r in rows]
        growth = np.asarray([r[1] for r in rows], dtype=np.float64)
        rewards = np.asarray([t.reward for t in trs], dtype=np.float64)
        hinges = np.asarray([t.cost for t in trs], dtype=np.float64)
        if cfg.objective == "penalty":
            rewards = rewards - cfg.penalty_weight * growth
            hinges_for_critic = growth
        elif cfg.objective == "folded":
            rewards = rewards - lam * hinges
            hinges_for_critic = hinges
        else:
            hinges_for_critic = hinges
        vr = np.asarray([t.value_r for t in trs] + [0.0], dtype=np.float64)
        vc = np.asarray([t.value_c for t in trs] + [0.0], dtype=np.float64)
        adv_r, ret_r = gae(rewards if cfg.objective != "lagrangian" else np.asarray([t.reward for t in trs]), vr, cfg.gamma, cfg.gae_lambda)
        if cfg.objective == "lagrangian":
            adv_c, ret_c = gae(hinges, vc, cfg.gamma, cfg.gae_lambda)
            use_lam = cfg.fixed_lambda if cfg.fixed_lambda is not None else lam
            adv = (adv_r - use_lam * adv_c) / (1.0 + use_lam)
        elif cfg.objective == "folded":
            adv_r, ret_r = gae(rewards, vr, cfg.gamma, cfg.gae_lambda)
            adv_c, ret_c = gae(hinges_for_critic, vc, cfg.gamma, cfg.gae_lambda)
            adv = adv_r
        else:
            adv_r, ret_r = gae(rewards, vr, cfg.gamma, cfg.gae_lambda)
            adv_c = np.zeros_like(adv_r)
            ret_c = gae(hinges_for_critic, vc, cfg.gamma, cfg.gae_lambda)[1]
            adv = adv_r
        for i, tr in enumerate(trs):
            pack.append((tr, adv[i], ret_r[i], ret_c[i]))
        advs.append(adv)
    return pack


def _ppo_update(policy: ActorCritic, optimizer: torch.optim.Optimizer, pack, cfg: TrainConfig) -> dict:
    obs = torch.as_tensor(np.stack([p[0].obs for p in pack]), dtype=torch.float32)
    mask = torch.as_tensor(np.stack([p[0].mask for p in pack]), dtype=torch.bool)
    actions = torch.as_tensor([p[0].action for p in pack], dtype=torch.long)
    old_logp = torch.as_tensor([p[0].logp for p in pack], dtype=torch.float32)
    adv = np.asarray([p[1] for p in pack], dtype=np.float64)
    # Standardize so the step size stays stable as λ changes.
    std = adv.std()
    if std > 1e-8:
        adv = (adv - adv.mean()) / (std + 1e-8)
    adv_t = torch.as_tensor(adv, dtype=torch.float32)
    ret_r = torch.as_tensor([p[2] for p in pack], dtype=torch.float32)
    ret_c = torch.as_tensor([p[3] for p in pack], dtype=torch.float32)
    n = len(pack)
    idx = np.arange(n)
    last = {}
    for _ in range(cfg.epochs):
        np.random.shuffle(idx)
        for start in range(0, n, cfg.minibatch):
            mb = idx[start : start + cfg.minibatch]
            if len(mb) < 2:
                continue
            mb_t = torch.as_tensor(mb, dtype=torch.long)
            logp, entropy = policy.log_prob(obs[mb_t], mask[mb_t], actions[mb_t])
            ratio = torch.exp(logp - old_logp[mb_t])
            unclipped = ratio * adv_t[mb_t]
            clipped = torch.clamp(ratio, 1.0 - cfg.clip, 1.0 + cfg.clip) * adv_t[mb_t]
            policy_loss = -torch.min(unclipped, clipped).mean()
            vr, vc = policy.values(obs[mb_t], mask[mb_t])
            value_loss = 0.5 * ((vr - ret_r[mb_t]).pow(2).mean() + (vc - ret_c[mb_t]).pow(2).mean())
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy.mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            optimizer.step()
            last = {
                "policy_loss": float(policy_loss.detach()),
                "value_loss": float(value_loss.detach()),
                "entropy": float(entropy.mean().detach()),
            }
    return last


def train(cfg: TrainConfig, out_dir: str | Path, probe: list[Program] | None = None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = _set_seeds(cfg.seed)
    env = EqSatEnv(
        k_extract=cfg.k_extract,
        drop_identity=cfg.drop_identity,
        drop_matches=cfg.drop_matches,
    )
    policy = ActorCritic(env.obs_dim, hidden=cfg.hidden)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    lam = 0.0 if cfg.fixed_lambda is None else float(cfg.fixed_lambda)
    steps = 0
    iteration = 0
    history = []
    t0 = time.time()
    while steps < cfg.total_steps:
        iteration += 1
        episodes = []
        violations = []
        gains = []
        ep_rewards = []
        for _ in range(cfg.workers):
            program = sample_train(rng, steps, cfg.total_steps, cfg.n_samples)
            rows = collect_episode_records(env, policy, program, cfg)
            if not rows:
                continue
            episodes.append(rows)
            steps += len(rows)
            violations.append(1.0 if env.violated else 0.0)
            gains.append(0.0 if env.C0 <= 1e-8 else max(0.0, (env.C0 - env.Cstar) / env.C0))
            ep_rewards.append(float(sum(r[0].reward for r in rows)))
        if not episodes:
            continue
        j_c = float(np.mean(violations))
        if cfg.objective == "lagrangian" and cfg.fixed_lambda is None:
            lam = max(0.0, lam + cfg.lr_lambda * (j_c - cfg.d))
        elif cfg.objective == "folded" and cfg.fixed_lambda is None:
            lam = max(0.0, lam + cfg.lr_lambda * (j_c - cfg.d))
        pack = _batch_advantages(episodes, cfg, lam)
        stats = _ppo_update(policy, optimizer, pack, cfg) if len(pack) >= 4 else {}
        rec = {
            "iteration": iteration,
            "steps": steps,
            "lambda": lam,
            "violation_rate": j_c,
            "mean_gain": float(np.mean(gains)) if gains else 0.0,
            "mean_reward": float(np.mean(ep_rewards)) if ep_rewards else 0.0,
            "seconds": time.time() - t0,
            **stats,
        }
        history.append(rec)
        if iteration % cfg.log_every == 0 or steps >= cfg.total_steps:
            probe_txt = ""
            if probe:
                from rondo.evaluate import run_policy

                pq = []
                pv = 0
                for prog in probe:
                    result = run_policy(policy, prog, cfg.nmax, cfg.tmax, env_kwargs={
                        "k_extract": cfg.k_extract,
                        "drop_identity": cfg.drop_identity,
                        "drop_matches": cfg.drop_matches,
                    })
                    if not result.violated and result.C0 > 1e-6:
                        pq.append(result.gain)
                    pv += int(result.violated)
                probe_txt = f" probe_gain={np.mean(pq) if pq else float('nan'):.3f} probe_viol={pv}/{len(probe)}"
            print(
                f"iter {iteration:4d} steps {steps:6d} λ={lam:.3f} "
                f"viol={j_c:.2f} gain={rec['mean_gain']:.3f} "
                f"H={stats.get('entropy', float('nan')):.3f}{probe_txt}",
                flush=True,
            )
    ckpt = {
        "state_dict": policy.state_dict(),
        "obs_dim": env.obs_dim,
        "hidden": cfg.hidden,
        "config": cfg.to_dict(),
        "lambda": lam,
        "history": history,
    }
    path = out_dir / f"rondo-seed{cfg.seed}.pt"
    torch.save(ckpt, path)
    return {"checkpoint": str(path), "lambda": lam, "steps": steps, "history": history, "policy": policy}
