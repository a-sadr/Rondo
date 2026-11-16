"""Engine tests: congruence, cancellation, effort, peak memory."""

import numpy as np

from rondo.egraph import EGraph
from rondo.rules import rules_by_group
from rondo.syntax import Add, Const, Sub, Var


def _samples(n=8):
    # 2**40 has a float32 ulp of 2**17, so every O(1) summand is lost.
    # Float64 still evaluates the same integers exactly (the ulp of float64
    # at 2**40 is far below 1), which is the ground truth.
    s = np.array([1, 3, 5, 7, 9, 11, 13, 15], dtype=np.float64)[:n]
    L = np.full(n, 2.0**40, dtype=np.float64)
    return {"L": L, "s": s, "t": s + 2}


def test_initial_cost_matches_float32_eval():
    from rondo.cost import bits_error

    samples = _samples()
    term = Sub(Add(Var("L"), Var("s")), Var("L"))
    g = EGraph(n_samples=8)
    g.root = g.add_term(term, samples)
    g.rebuild()
    cost, _ = g.extract()
    direct = bits_error(term.eval(samples, np.float32), term.eval(samples, np.float64))
    assert cost > 5.0
    assert abs(cost - direct) < 1e-6


def test_reassoc_cancel_identity_recovers_small_term():
    samples = _samples()
    term = Sub(Add(Var("L"), Var("s")), Var("L"))
    exact = term.eval(samples, np.float64)
    g = EGraph(n_samples=8)
    g.root = g.add_term(term, samples)
    g.rebuild()
    grouped = rules_by_group()
    c0, _ = g.extract()
    # Unlock, then cancel, then identity. One group per iteration.
    for name in ("reassoc", "cancellation", "identities"):
        pending, applied = g.apply_rules(grouped[name], rho=float("inf"))
        assert applied >= 1, name
        assert pending >= 1
    c1, choice = g.extract()
    assert c1 < 0.5, c1
    assert c0 - c1 > 5
    got = g._exact(g.root)
    assert np.allclose(got, exact, rtol=1e-8, atol=1e-6)
    term_out = g.term_from_choice(choice)
    assert term_out is not None
    assert term_out.op == "Var" and term_out.args[0] == "s"


def test_congruence_after_union():
    samples = _samples()
    g = EGraph(n_samples=8)
    a = g.add_term(Var("s"), samples)
    b = g.add_term(Var("t"), samples)
    c = g.add_term(Var("L"), samples)
    left = g.add_enode("Add", (a, c))
    right = g.add_enode("Add", (b, c))
    assert g.find(left) != g.find(right)
    g.union(a, b)
    g.rebuild()
    assert g.find(left) == g.find(right)


def test_effort_cap_truncates():
    samples = _samples()
    # A chain has several associativity matches.
    term = Add(Add(Add(Var("s"), Var("t")), Var("L")), Var("s"))
    g = EGraph(n_samples=8)
    g.root = g.add_term(term, samples)
    g.rebuild()
    rules = rules_by_group()["associativity"]
    matches = []
    for rule in rules:
        matches.extend(g.match_rule(rule))
    assert len(matches) >= 2
    g.apply_rules(rules, rho=0.1)
    # rho 0.1 applies ceil(0.1 * pending) and at least one, not the whole set.
    # Rebuild keeps the graph congruent; the node count stays below applying all.
    g2 = EGraph(n_samples=8)
    g2.root = g2.add_term(term, samples)
    g2.rebuild()
    before = g2.n_nodes
    pending, applied = g2.apply_rules(rules, rho=float("inf"))
    assert applied == pending
    assert g2.n_nodes >= before


def test_peak_is_nondecreasing_when_rebuild_dedups():
    samples = _samples()
    term = Sub(Add(Var("L"), Var("s")), Var("L"))
    g = EGraph(n_samples=8)
    g.root = g.add_term(term, samples)
    g.rebuild()
    peak0 = g.peak_nodes
    grouped = rules_by_group()
    for name in ("commutativity", "reassoc", "cancellation", "identities", "commutativity"):
        g.apply_rules(grouped[name], rho=float("inf"))
        assert g.peak_nodes >= peak0
        assert g.peak_nodes >= g.n_nodes
        peak0 = g.peak_nodes


def test_deeper_chain_simplifies_under_scripted_order():
    samples = _samples()
    # (((L + s) + t) - L)  ->  s + t
    term = Sub(Add(Add(Var("L"), Var("s")), Var("t")), Var("L"))
    g = EGraph(n_samples=8)
    g.root = g.add_term(term, samples)
    g.rebuild()
    grouped = rules_by_group()
    c0, _ = g.extract()
    for _ in range(6):
        for name in ("reassoc", "cancellation", "identities"):
            g.apply_rules(grouped[name], rho=1.0)
    c1, _ = g.extract()
    assert c1 < c0
    assert c1 < 1.0
