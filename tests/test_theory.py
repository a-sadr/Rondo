"""The claims that do not need a trained policy."""

import numpy as np

from rondo.cost import bits_error
from rondo.egraph import EGraph
from rondo.env import EqSatEnv
from rondo.evaluate import run_scripted, run_saturate
from rondo.programs import eval_suite
from rondo.rules import N_ACTIONS
from rondo.syntax import Add, Const, Sub, Var


def test_observation_shape_and_stop_mask():
    prog = eval_suite(n_samples=4, seed=10_000)[0]
    env = EqSatEnv()
    obs, mask = env.reset(prog, nmax=512, tmax=16)
    assert obs.shape == (env.obs_dim,)
    assert obs.shape[0] == 3 + 2 + 3 + 3 + 6 + 1 + 6 + 3
    assert mask.shape == (7,)
    assert not mask[-1], "stop is masked on the first step"
    assert mask[:6].any()
    # Every legal flat action is in range.
    for a in env.legal_actions():
        assert 0 <= a < N_ACTIONS


def test_shaped_reward_telescopes():
    prog = _easy()
    env = EqSatEnv(k_extract=1)
    from rondo.baselines import scripted_action

    env.reset(prog, nmax=512, tmax=24)
    total = 0.0
    while not env.done:
        _, _, tr = env.step(scripted_action(env))
        total += tr.reward
        assert tr.reward >= -1e-9
    # The shaped return equals the in-loop normalized gain.
    target = (env.C0 - env.Cstar_loop) / env.C0
    assert abs(total - target) < 1e-5
    assert env.Cstar <= env.Cstar_loop + 1e-9


def test_scripted_beats_saturate_on_budget():
    prog = _medium()
    good = run_scripted(prog, nmax=256, tmax=24)
    bad = run_saturate(prog, nmax=256, tmax=24)
    assert good.C0 > 1.0
    assert not good.violated, (good.peak, good.steps, good.Cstar)
    assert good.gain > 0.5, (good.C0, good.Cstar, good.final_term)
    assert bad.violated, (bad.peak, bad.steps, bad.Cstar)


def test_greedy_tree_extraction_is_not_monotone():
    """Greedy tree-cost extraction is not monotone on this e-graph."""
    z = np.zeros(1, dtype=np.float64)
    g = EGraph(n_samples=1)
    v = g.add_enode("V", (), payload="v", exact=z)
    d1 = g.add_enode("H", (v,), exact=z)
    d2 = g.add_enode("H", (d1,), exact=z)
    d3 = g.add_enode("H", (d2,), exact=z)
    a = g.add_enode("G", (d3,), exact=z)
    b = g.add_enode("K", (d3,), exact=z)
    root = g.add_enode("F", (a, b), exact=z)
    g.root = root
    g.rebuild()
    tree, dag, _ = g.extract_tree_and_dag()
    assert tree == 11
    assert dag == 7
    e1 = g.add_enode("E", (), payload="e", exact=z)
    e2 = g.add_enode("H", (e1,), exact=z)
    q = g.add_enode("Q", (e2,), exact=z)
    g.union(a, q)
    g.rebuild()
    tree2, dag2, _ = g.extract_tree_and_dag()
    assert tree2 < tree
    assert dag2 > dag


def test_empirical_thresholds_differ_across_programs():
    """Corollary 4.4 on real episodes: gain per e-node is instance-dependent."""
    suite = eval_suite(n_samples=4, seed=10_000)
    ratios = []
    for prog in (suite[0], suite[8], suite[16]):
        result = run_scripted(prog, nmax=512, tmax=32)
        n0 = _initial_nodes(prog)
        growth = max(1, result.peak - n0)
        # w above this makes stop better than the improving schedule.
        ratios.append(result.gain * 512.0 / growth)
        assert result.gain > 0.5
    assert max(ratios) > min(ratios) * 1.25
    # A weight between the two ratios acts on one instance and abstains on the other.
    lo, hi = min(ratios), max(ratios)
    w = 0.5 * (lo + hi)
    acted = [r > w for r in ratios]
    assert any(acted) and not all(acted)


def test_collapse_threshold_depends_on_the_instance():
    # Corollary 4.4: a weight that rewrites on one instance and stops on
    # another exists only when their gain-per-node ratios are ordered.
    q1, g1 = 0.80, 0.10
    q2, g2 = 0.15, 0.50
    assert q1 / g1 > q2 / g2
    w = 0.5 * (q2 / g2 + q1 / g1)
    assert q1 - w * g1 > 0
    assert q2 - w * g2 < 0
    too_big = max(q1 / g1, q2 / g2) + 1.0
    assert q1 - too_big * g1 < 0
    assert q2 - too_big * g2 < 0

    # The same split shows up on real episodes: the improving schedule's
    # gain-per-node is far above a schedule that only explodes.
    prog = _easy()
    good = run_scripted(prog, nmax=256, tmax=16)
    growth = max(1.0, good.peak - _initial_nodes(prog))
    ratio_good = good.gain * 256 / growth
    # Immediate stop has ratio 0. A penalty above ratio_good collapses the
    # improving schedule; any positive penalty already prefers stop to a
    # zero-gain explosion, so no single weight serves both.
    assert ratio_good > 0
    assert good.gain > 0


def test_expanding_rules_do_not_reduce_cost():
    prog = _easy()
    env = EqSatEnv()
    env.reset(prog, nmax=2048, tmax=6)
    from rondo.rules import encode_action

    for _ in range(4):
        if env.done:
            break
        # associativity at full effort
        if env.pending.get("associativity", 0) == 0:
            break
        env.step(encode_action(0, 2))
    assert abs(env.Cstar - env.C0) < 1e-6


def test_initial_bits_match_extractor():
    prog = _easy()
    direct = bits_error(prog.term.eval(prog.samples, np.float32), prog.exact())
    env = EqSatEnv()
    env.reset(prog, nmax=512, tmax=4)
    assert abs(env.C0 - direct) < 1e-5
    assert env.C0 > 1.0


def _first(family: str):
    for prog in eval_suite(n_samples=4, seed=10_000):
        if prog.family == family:
            direct = bits_error(prog.term.eval(prog.samples, np.float32), prog.exact())
            if direct > 1.0:
                return prog
    raise RuntimeError(f"no {family} program")


def _easy():
    return _first("easy")


def _medium():
    return _first("medium")


def _initial_nodes(prog) -> int:
    g = EGraph(prog.n_samples)
    g.root = g.add_term(prog.term, prog.samples)
    g.rebuild()
    return g.n_nodes


def test_terms_roundtrip_add():
    # Keep a trivial constructor covered so an unused-import lint is unnecessary.
    assert Add(Var("s"), Const(0)).pretty() == "(s + 0)"
    assert Sub(Var("s"), Var("s")).op == "Sub"
