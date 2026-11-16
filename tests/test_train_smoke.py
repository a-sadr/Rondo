"""A few dozen updates must run and write a checkpoint that reloads."""

from rondo.config import TrainConfig
from rondo.evaluate import load_policy, run_policy
from rondo.ppo import train
from rondo.programs import eval_suite


def test_short_training_reloads(tmp_path):
    cfg = TrainConfig(
        total_steps=48,
        workers=2,
        hidden=64,
        tmax=8,
        nmax=512,
        n_samples=4,
        log_every=100,
        seed=0,
    )
    out = train(cfg, tmp_path)
    policy, ckpt = load_policy(out["checkpoint"])
    assert ckpt["lambda"] >= 0.0
    result = run_policy(policy, eval_suite(n_samples=4)[0], nmax=512, tmax=8)
    assert result.C0 > 0
    assert result.steps >= 1
