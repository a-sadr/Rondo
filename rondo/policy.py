"""Factored actor and two critics.

The policy is ``π(a|o) = π^g(i|o) · π^e(b|o, i)`` with stop living in the group
head. Reward and cost critics are separate networks so the Lagrangian
multiplier never enters the scalar reward.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from rondo.rules import EFFORTS, GROUPS, N_ACTIONS, STOP_INDEX


def _mlp(in_dim: int, hidden: int, out_dim: int | None = None) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Linear(in_dim, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
    ]
    if out_dim is not None:
        layers.append(nn.Linear(hidden, out_dim))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 256, n_groups: int = len(GROUPS) + 1):
        super().__init__()
        self.n_groups = n_groups
        self.n_efforts = len(EFFORTS)
        self.actor = _mlp(obs_dim, hidden)
        self.group_head = nn.Linear(hidden, n_groups)
        # Effort is conditioned on the group, including a learned group embedding
        # added to the actor features.
        self.group_embed = nn.Embedding(n_groups, hidden)
        self.effort_head = nn.Linear(hidden, self.n_efforts)
        self.reward_critic = _mlp(obs_dim, hidden, 1)
        self.cost_critic = _mlp(obs_dim, hidden, 1)

    def _tensors(self, obs, mask, device):
        if not isinstance(obs, torch.Tensor):
            obs_t = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=device)
        else:
            obs_t = obs
        if obs_t.ndim == 1:
            obs_t = obs_t.unsqueeze(0)
        if not isinstance(mask, torch.Tensor):
            mask_t = torch.as_tensor(np.asarray(mask), dtype=torch.bool, device=device)
        else:
            mask_t = mask
        if mask_t.ndim == 1:
            mask_t = mask_t.unsqueeze(0)
        return obs_t, mask_t

    def forward_heads(self, obs, mask):
        device = next(self.parameters()).device
        obs_t, mask_t = self._tensors(obs, mask, device)
        h = self.actor(obs_t)
        group_logits = self.group_head(h)
        group_logits = group_logits.masked_fill(~mask_t, -1e9)
        return obs_t, h, group_logits

    def log_prob(self, obs, mask, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(log π(a|o), entropy)`` for a batch of flat actions."""
        _, h, group_logits = self.forward_heads(obs, mask)
        group_dist = Categorical(logits=group_logits)
        actions = actions.long()
        groups = torch.where(
            actions == N_ACTIONS - 1,
            torch.full_like(actions, STOP_INDEX),
            torch.div(actions, self.n_efforts, rounding_mode="floor"),
        )
        efforts = torch.remainder(actions, self.n_efforts)
        is_stop = actions == N_ACTIONS - 1
        effort_h = h + self.group_embed(groups.clamp(min=0, max=self.n_groups - 1))
        effort_logits = self.effort_head(effort_h)
        effort_dist = Categorical(logits=effort_logits)
        logp = group_dist.log_prob(groups)
        logp = logp + torch.where(is_stop, torch.zeros_like(logp), effort_dist.log_prob(efforts))
        entropy = group_dist.entropy() + torch.where(
            is_stop, torch.zeros_like(logp), effort_dist.entropy()
        )
        return logp, entropy

    def values(self, obs, mask) -> tuple[torch.Tensor, torch.Tensor]:
        obs_t, _ = self._tensors(obs, mask, next(self.parameters()).device)
        # Critics do not depend on the mask; ``mask`` is accepted so callers
        # can pass the same batch.
        vr = self.reward_critic(obs_t).squeeze(-1)
        vc = self.cost_critic(obs_t).squeeze(-1)
        return vr, vc

    @torch.no_grad()
    def act(self, obs, mask, deterministic: bool = False) -> tuple[int, float, float, float]:
        _, h, group_logits = self.forward_heads(obs, mask)
        group_dist = Categorical(logits=group_logits)
        if deterministic:
            group = int(torch.argmax(group_logits, dim=-1).item())
        else:
            group = int(group_dist.sample().item())
        logp = group_dist.log_prob(torch.tensor([group], device=group_logits.device))
        if group == STOP_INDEX:
            action = N_ACTIONS - 1
        else:
            effort_h = h + self.group_embed(torch.tensor([group], device=h.device))
            effort_logits = self.effort_head(effort_h)
            effort_dist = Categorical(logits=effort_logits)
            if deterministic:
                effort = int(torch.argmax(effort_logits, dim=-1).item())
            else:
                effort = int(effort_dist.sample().item())
            logp = logp + effort_dist.log_prob(torch.tensor([effort], device=h.device))
            action = group * self.n_efforts + effort
        vr, vc = self.values(obs, mask)
        return action, float(logp.item()), float(vr.item()), float(vc.item())


def gae(rewards: np.ndarray, values: np.ndarray, gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Generalized advantage estimation. ``values`` has length ``T+1`` and ``values[T]=0``."""
    t = len(rewards)
    adv = np.zeros(t, dtype=np.float64)
    last = 0.0
    for i in range(t - 1, -1, -1):
        delta = rewards[i] + gamma * values[i + 1] - values[i]
        last = delta + gamma * lam * last
        adv[i] = last
    returns = adv + values[:-1]
    return adv, returns
