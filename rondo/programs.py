"""Arithmetic programs with a hidden cancellation.

Every program is a sum of small terms and one or more huge terms, minus those
huge terms. The real value is the small sum. In float32 the huge terms have a
unit in the last place far above the small sum, so the small sum is destroyed
and only a symbolic cancellation brings it back. Associativity and
distributivity grow the e-graph, re-association unlocks ``x - x``, and
cancellation is where the cost falls.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rondo.cost import bits_error
from rondo.syntax import Add, Mul, Sub, Term, Var

# Float32 ulp at 2**40 is 2**17. Small O(1) summands disappear.
LARGE_POWERS = (40, 41, 42)


@dataclass
class Program:
    id: str
    term: Term
    samples: dict[str, np.ndarray]
    split: str
    family: str

    @property
    def n_samples(self) -> int:
        return int(next(iter(self.samples.values())).shape[0])

    def exact(self) -> np.ndarray:
        return self.term.eval(self.samples, np.float64)


def _large_vector(rng: np.random.Generator, n: int) -> np.ndarray:
    exps = rng.choice(LARGE_POWERS, size=n)
    return np.power(2.0, exps).astype(np.float64)


def _small_vector(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.integers(1, 9, size=n).astype(np.float64)


def _roles_to_samples(rng, roles: dict[str, str], n: int) -> dict[str, np.ndarray]:
    samples = {}
    for name, role in roles.items():
        if role == "large":
            samples[name] = _large_vector(rng, n)
        else:
            samples[name] = _small_vector(rng, n)
    return samples


def build_cancel_term(
    rng: np.random.Generator,
    n_small: int,
    n_large: int,
    distractor: bool,
) -> tuple[Term, dict[str, str]]:
    """Left-associated sum of smalls, larges and an optional product, minus larges."""
    smalls = [f"s{i}" for i in range(n_small)]
    larges = [f"L{i}" for i in range(n_large)]
    roles = {s: "small" for s in smalls}
    roles.update({name: "large" for name in larges})
    parts: list[Term] = [Var(s) for s in smalls]
    parts += [Var(name) for name in larges]
    if distractor:
        roles.update({"a": "small", "b": "small", "c": "small"})
        parts.append(Mul(Add(Var("a"), Var("b")), Var("c")))
    order = list(range(len(parts)))
    rng.shuffle(order)
    acc = parts[order[0]]
    for i in order[1:]:
        acc = Add(acc, parts[i])
    for name in larges:
        acc = Sub(acc, Var(name))
    return acc, roles


def generate_program(
    rng: np.random.Generator,
    *,
    ident: str,
    split: str,
    n_small: int,
    n_large: int,
    distractor: bool,
    mutation_depth: int,
    n_samples: int,
    family: str,
) -> Program:
    term, roles = build_cancel_term(rng, n_small, n_large, distractor)
    samples = _roles_to_samples(rng, roles, n_samples)
    term, samples = mutate(term, samples, mutation_depth, rng)
    return Program(ident, term, samples, split, family)


def mutate(term: Term, samples: dict[str, np.ndarray], depth: int, rng: np.random.Generator):
    """Semantics-preserving mutations: commute, reassociate, distribute, widen.

    A candidate is kept only when float64 evaluation on ``samples`` agrees.
    """
    if depth <= 0:
        return term, samples
    base = term.eval(samples, np.float64)
    for _ in range(depth):
        kind = int(rng.integers(0, 4))
        if kind == 0:
            cand = _mutate_commute(term, rng)
            new_samples = samples
        elif kind == 1:
            cand = _mutate_reassoc(term, rng)
            new_samples = samples
        elif kind == 2:
            cand = _mutate_distrib(term, rng)
            new_samples = samples
        else:
            cand, new_samples = _mutate_widen(term, samples, rng)
        if cand is None:
            continue
        got = cand.eval(new_samples, np.float64)
        # Widening adds a variable; the original samples still determine ``base``.
        # Re-evaluate the original term against the shared variables.
        if new_samples is not samples:
            base_now = term.eval(new_samples, np.float64)
        else:
            base_now = base
        if got.shape == base_now.shape and np.allclose(got, base_now, rtol=1e-6, atol=1e-5):
            term, samples = cand, new_samples
            base = got
    return term, samples


def _walk_replace(term: Term, target: int, build, counter: list[int]) -> Term:
    # Count binary nodes only, matching ``_n_binary``.
    if term.op in ("Var", "Const"):
        return term
    counter[0] += 1
    if counter[0] == target:
        return build(term)
    args = tuple(_walk_replace(a, target, build, counter) for a in term.args)
    return Term(term.op, args)


def _n_binary(term: Term) -> int:
    if term.op in ("Var", "Const"):
        return 0
    return 1 + sum(_n_binary(a) for a in term.args)


def _mutate_commute(term: Term, rng) -> Term | None:
    n = _n_binary(term)
    if n == 0:
        return None
    # Try a handful of nodes; swap the first Add/Mul we land on.
    for _ in range(4):
        target = int(rng.integers(1, n + 1))
        found = []

        def build(node: Term) -> Term:
            if node.op in ("Add", "Mul"):
                found.append(node)
                return Term(node.op, (node.args[1], node.args[0]))
            return node

        cand = _walk_replace(term, target, build, [0])
        if found:
            return cand
    return None


def _mutate_reassoc(term: Term, rng) -> Term | None:
    n = _n_binary(term)
    if n == 0:
        return None
    target = int(rng.integers(1, n + 1))

    def build(node: Term) -> Term:
        # ((a op b) op c) -> (a op (b op c)) for Add.
        if (
            node.op == "Add"
            and isinstance(node.args[0], Term)
            and node.args[0].op == "Add"
        ):
            a, b = node.args[0].args
            c = node.args[1]
            return Add(a, Add(b, c))
        if (
            node.op == "Add"
            and isinstance(node.args[1], Term)
            and node.args[1].op == "Add"
        ):
            a = node.args[0]
            b, c = node.args[1].args
            return Add(Add(a, b), c)
        return node

    return _walk_replace(term, target, build, [0])


def _mutate_distrib(term: Term, rng) -> Term | None:
    n = _n_binary(term)
    if n == 0:
        return None
    target = int(rng.integers(1, n + 1))

    def build(node: Term) -> Term:
        if node.op == "Mul" and isinstance(node.args[1], Term) and node.args[1].op == "Add":
            a = node.args[0]
            b, c = node.args[1].args
            return Add(Mul(a, b), Mul(a, c))
        return node

    return _walk_replace(term, target, build, [0])


def _mutate_widen(term: Term, samples: dict[str, np.ndarray], rng):
    n = _n_binary(term)
    if n == 0:
        return None, samples
    name = f"W{len(samples)}"
    n_samples = next(iter(samples.values())).shape[0]
    new_samples = dict(samples)
    new_samples[name] = _large_vector(rng, int(n_samples))
    target = int(rng.integers(1, n + 1))

    def build(node: Term) -> Term:
        return Sub(Add(node, Var(name)), Var(name))

    return _walk_replace(term, target, build, [0]), new_samples


def eval_suite(n_samples: int = 8, seed: int = 10_000) -> list[Program]:
    """Held-out programs. Training never draws these seeds."""
    specs = []
    # Easy: short chain. Medium: wider, sometimes a product.
    # Hard: curriculum mutations, with a product so distributivity can grow the e-graph.
    for i in range(8):
        specs.append((f"easy-{i}", 1 + (i % 3), 1, False, 0, "easy"))
    for i in range(8):
        specs.append((f"med-{i}", 3 + (i % 3), 1, i % 2 == 0, 1, "medium"))
    for i in range(8):
        specs.append((f"hard-{i}", 4 + (i % 4), 1, True, 2 + (i % 2), "hard"))
    programs = []
    for offset, (ident, n_small, n_large, distractor, depth, family) in enumerate(specs):
        chosen = None
        for attempt in range(8):
            rng = np.random.default_rng(seed + offset * 17 + attempt * 10007)
            prog = generate_program(
                rng,
                ident=ident,
                split="eval",
                n_small=n_small,
                n_large=n_large,
                distractor=distractor,
                mutation_depth=depth,
                n_samples=n_samples,
                family=family,
            )
            initial = bits_error(
                prog.term.eval(prog.samples, np.float32),
                prog.term.eval(prog.samples, np.float64),
            )
            chosen = prog
            if initial >= 1.0:
                break
        programs.append(chosen)
    return programs


def sample_train(rng: np.random.Generator, step: int, total: int, n_samples: int) -> Program:
    """Curriculum: mutation depth and chain width grow with the training step."""
    progress = min(1.0, step / max(1, total))
    n_small = 1 + int(progress * 5)
    n_small = int(np.clip(n_small + int(rng.integers(0, 2)), 1, 7))
    n_large = 1 if progress < 0.6 or rng.random() < 0.7 else 2
    depth = int(progress * 4)
    if rng.random() < progress:
        depth += 1
    distractor = progress > 0.35 and rng.random() < 0.55
    return generate_program(
        rng,
        ident=f"train-{step}-{int(rng.integers(0, 1_000_000))}",
        split="train",
        n_small=n_small,
        n_large=n_large,
        distractor=distractor,
        mutation_depth=depth,
        n_samples=n_samples,
        family="train",
    )
