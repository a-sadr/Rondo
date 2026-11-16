# Rondo

Rondo schedules equality saturation from inside the e-graph. At each step it reads telemetry and chooses a rewrite-rule group, a relative effort, or stop. The objective is extracted program quality, subject to a bound on the probability of exceeding a peak e-node budget.

## Requirements

- Python 3.10 or newer
- The packages in `requirements.txt` (NumPy, SciPy, PyTorch, Matplotlib, pytest)

## Setup

```bash
python3 -m pip install -r requirements.txt
export PYTHONPATH="$PWD"
```

A virtual environment is optional.

## Quick run

```bash
./quick_run.sh
```

This installs the packages in `requirements.txt`, then runs `experiments/run_smoke.py`. Flags after the script name are passed through to that command.

```bash
./quick_run.sh --total-steps 12000
```

## Layout

```
quick_run.sh      quick build and run script
rondo/            e-graph, environment, policy, PPO-Lagrangian, baselines
experiments/      scripts for running experimetns
tests/            engine, theory, and training checks
```

## Running

One command trains the scheduler and prints it next to saturation and egg's default backoff. The result is written under `results/`. Evaluation uses the same peak budget, horizon, and extraction interval as the run.

```bash
python3 experiments/run.py
python3 experiments/run.py --default
```

Pass nothing, or pass `--default` alone, for the built-in settings. A flag you leave out keeps its built-in setting. `--default` cannot be combined with other flags.

- `--default` runs with the built-in settings.
- `--total-steps` is the number of environment steps.
- `--workers` is the number of episodes in one update.
- `--tmax` is the maximum steps in one episode.
- `--nmax` is the peak e-node budget.
- `--d` is the allowed violation rate.
- `--gamma` is the discount.
- `--gae-lambda` is the GAE parameter.
- `--clip` is the PPO clip range.
- `--lr` is the policy learning rate.
- `--lr-lambda` is the dual learning rate.
- `--hidden` is the MLP width.
- `--k-extract` is how often the cost is extracted, in steps.
- `--epochs` is the number of PPO epochs per update.
- `--minibatch` is the minibatch size.
- `--entropy-coef` is the entropy bonus.
- `--value-coef` is the value-loss weight.
- `--max-grad-norm` is the gradient clip.
- `--seed` is the training seed.
- `--objective` is `lagrangian`, `folded`, or `penalty`.
- `--penalty-weight` scales the penalty objective.
- `--fixed-lambda` freezes the dual variable at the given value. When omitted, the dual variable moves during training.
- `--drop-identity` drops the identity features from the observation.
- `--drop-matches` drops the per-group match counts from the observation.
- `--n-samples` is the number of float samples per program.
- `--log-every` prints a line every this many updates.
- `--help` prints the flags.

```bash
python3 experiments/run.py --total-steps 6000 --workers 4 --nmax 512 --tmax 24 --n-samples 4
python3 experiments/run.py --objective penalty --penalty-weight 1
```

`experiments/run_smoke.py` is the same command with a short built-in setting. It accepts the same flags. `--default` there means that short setting, and it cannot be combined with other flags. Its result is written under `results/smoke/`.

```bash
python3 experiments/run_smoke.py
python3 experiments/run_smoke.py --total-steps 96
```

### Tests

```bash
python3 -m pytest -q tests
```

The suite checks congruence and rebuild, the non-monotone extractor, running-best shaping, the instance-dependent collapse threshold, and a short training run of the scheduler that reloads its checkpoint.

### Training

```python
from rondo.config import TrainConfig
from rondo.ppo import train

info = train(TrainConfig(total_steps=6000, workers=4, nmax=512, tmax=24, n_samples=4, seed=0), "results")
```

`rondo.config.paper_profile` packages that full run (five seeds, budgets 2¹⁶ through 2²²). `rondo.config.quick_profile` is the same pipeline at a smaller budget and step count.

Schedulers that share the engine live in `rondo.evaluate`: saturation, egg's backoff scheduler, round-robin, random, UCB1, MCTS, the offline beam, and a loaded policy (`run_policy`).

Ablations use the same trainer.

## Using another domain

A domain is a rule list, a cost the e-graph can extract, and a program sampler. The policy sees only `EqSatEnv.obs_dim`.

```python
from rondo.config import TrainConfig
from rondo.egraph import Pattern, Rule
from rondo.env import EqSatEnv
from rondo.ppo import train

rules = [
    Rule(
        "my-assoc",
        "associativity",
        Pattern.op_pat("Add", Pattern.op_pat("Add", Pattern.var("?a"), Pattern.var("?b")), Pattern.var("?c")),
        Pattern.op_pat("Add", Pattern.var("?a"), Pattern.op_pat("Add", Pattern.var("?b"), Pattern.var("?c"))),
    ),
]
env = EqSatEnv(rules=rules, k_extract=4)
cfg = TrainConfig()  # Nmax=2**20, 4.2e6 steps
# train() samples rondo.programs.sample_train. Point that function at another
# distribution, or call rondo.ppo.collect_episode_records on episodes you build.
```

`TrainConfig.objective` is `lagrangian`, `folded`, or `penalty`. `drop_identity` and `drop_matches` drop those parts of the observation. `EGraph.add_term`, `apply_rules`, and `extract` are the engine operations a new scheduler calls.

`TrainConfig(nmax=..., tmax=...)` changes the budget or the horizon. Counts in the observation are divided by N_max and costs by C_0, so a trained policy can be evaluated at another budget through `rondo.evaluate.run_policy`.

## Code map

- `rondo/env.py` maximizes normalized cost reduction subject to Pr[peak > N_max] ≤ d. The in-loop reward is the running-best potential F_t = (C\*_t − C\*_{t+1})/C_0. The cost critic trains on the hinge. The dual variable updates from the 0/1 violation indicator.
- `rondo/rules.py` has six groups and four relative efforts, plus stop. A group with no pending productive match is masked, and stop is masked on the first step.
- The observation is topography (3), objective (2), two-step kinematics (3), budget (3), one log match-count per rule group, the previous action, and identity features (operator histogram, root depth, mean arity, leaf fraction).
- `rondo/ppo.py` is PPO with GAE and separate critics. The combined advantage is (A_R − λ A_C)/(1+λ), then λ ← [λ + η_λ(Ĵ_C − d)]_+.
- `rondo/baselines.py` has unscheduled saturation, egg's backoff scheduler, round-robin, random, UCB1, MCTS, and the offline beam. `scripted` is the expand-then-harvest schedule.

## License and citation

Rondo is under the MIT license in `LICENSE`. Citation metadata is in `CITATION.cff`.
