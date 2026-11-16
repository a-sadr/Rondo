"""E-graph with equality saturation, effort caps, and greedy extraction.

The engine is the piece Rondo schedules. It applies a named rule group under
an effort cap, reports pre-truncation match counts, exposes O(1) size
telemetry, and extracts on demand.

Node identity is hash-consed. Rebuild restores congruence. The live node
count can fall when rebuild merges duplicates; ``peak_nodes`` does not.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from rondo.cost import bits_error
from rondo.syntax import BINARY, Term, apply_op

ENUM_CAP = 4096


@dataclass
class Pattern:
    """Left- or right-hand side.

    ``kind`` is ``op`` (an operator with child patterns), ``var`` (a named
    hole), or ``const`` (a literal).
    """

    kind: str
    op: str = ""
    args: tuple = ()
    name: str = ""
    value: float = 0.0

    @staticmethod
    def op_pat(op: str, *args: "Pattern") -> "Pattern":
        return Pattern("op", op=op, args=args)

    @staticmethod
    def var(name: str) -> "Pattern":
        return Pattern("var", name=name)

    @staticmethod
    def const(value: float) -> "Pattern":
        return Pattern("const", value=float(value))


@dataclass
class Rule:
    name: str
    group: str
    lhs: Pattern
    rhs: Pattern
    # Optional predicate on the substitution's exact vectors. Used to keep
    # division rules off zero.
    condition: object = None


@dataclass
class Match:
    rule: Rule
    eclass: int
    subst: dict


class EGraph:
    def __init__(self, n_samples: int):
        self.n_samples = int(n_samples)
        self.parent: list[int] = []
        self.rank: list[int] = []
        self.op: list[str] = []
        self.children: list[tuple] = []
        self.eclass: list[int] = []
        self.payload: list = []
        self.hashcons: dict[tuple, int] = {}
        self.live: set[int] = set()
        self.class_nodes: dict[int, list[int]] = defaultdict(list)
        self.op_nodes: dict[str, list[int]] = defaultdict(list)
        self.exact: dict[int, np.ndarray] = {}
        # Float64 literal of each variable or constant node. Extraction reads
        # these so a simplified variable is scored as that variable, not as the
        # float32 evaluation of some larger congruent term.
        self.literal: dict[int, np.ndarray] = {}
        self.peak_nodes = 0
        self.root: int | None = None
        self._clean = True
        # When set, ``apply_matches`` stops once the live-node peak crosses it.
        # The crossing application itself is kept, so the violation is recorded.
        self.node_budget: int | None = None

    # Union-find -----------------------------------------------------------
    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _exact(self, ec: int) -> np.ndarray:
        return self.exact[self.find(ec)]

    def union(self, a: int, b: int) -> bool:
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1
        ea = self.exact.get(a)
        eb = self.exact.get(b)
        if ea is None and eb is not None:
            self.exact[a] = eb
        self._clean = False
        return True

    # Construction ---------------------------------------------------------
    def _compute_exact(self, op: str, children: tuple, payload) -> np.ndarray:
        if op == "Const":
            return np.full(self.n_samples, float(payload), dtype=np.float64)
        if op == "Var":
            raise RuntimeError("variable exact values must be supplied")
        vecs = [self._exact(c) for c in children]
        return np.asarray(apply_op(op, vecs, np.float64), dtype=np.float64)

    def add_enode(self, op: str, children: tuple, payload=None, exact=None) -> int:
        children = tuple(self.find(c) for c in children)
        key = (op, children, payload)
        hit = self.hashcons.get(key)
        if hit is not None and hit in self.live:
            return self.find(self.eclass[hit])
        nid = len(self.op)
        ec = len(self.parent)
        self.parent.append(ec)
        self.rank.append(0)
        self.op.append(op)
        self.children.append(children)
        self.eclass.append(ec)
        self.payload.append(payload)
        self.hashcons[key] = nid
        self.live.add(nid)
        self.class_nodes[ec].append(nid)
        self.op_nodes[op].append(nid)
        if exact is None:
            exact = self._compute_exact(op, children, payload)
        exact = np.asarray(exact, dtype=np.float64).copy()
        self.exact[ec] = exact
        if op == "Var":
            self.literal[nid] = exact.copy()
        elif op == "Const":
            self.literal[nid] = np.full(self.n_samples, float(payload), dtype=np.float64)
        self.peak_nodes = max(self.peak_nodes, len(self.live))
        return ec

    def add_term(self, term: Term, samples: dict[str, np.ndarray]) -> int:
        if term.op == "Var":
            name = term.args[0]
            vec = np.asarray(samples[name], dtype=np.float64)
            if vec.shape != (self.n_samples,):
                raise ValueError(f"samples for {name} have shape {vec.shape}")
            return self.add_enode("Var", (), payload=name, exact=vec)
        if term.op == "Const":
            return self.add_enode("Const", (), payload=float(term.args[0]))
        if term.op not in BINARY:
            raise ValueError(term.op)
        kids = tuple(self.add_term(a, samples) for a in term.args)
        return self.add_enode(term.op, kids)

    # Telemetry ------------------------------------------------------------
    @property
    def n_nodes(self) -> int:
        return len(self.live)

    @property
    def n_classes(self) -> int:
        return len(self.class_nodes)

    def reindex(self) -> None:
        self.class_nodes = defaultdict(list)
        self.op_nodes = defaultdict(list)
        for nid in list(self.live):
            ec = self.find(self.eclass[nid])
            self.eclass[nid] = ec
            self.class_nodes[ec].append(nid)
            self.op_nodes[self.op[nid]].append(nid)

    def rebuild(self) -> None:
        """Restore congruence. Idempotent once the hash-cons is canonical."""
        for _ in range(64):
            merged = False
            items = [(nid, self.op[nid], self.children[nid], self.payload[nid]) for nid in list(self.live)]
            self.hashcons.clear()
            self.live.clear()
            for nid, op, ch, payload in items:
                new_ch = tuple(self.find(c) for c in ch)
                self.children[nid] = new_ch
                ec = self.find(self.eclass[nid])
                self.eclass[nid] = ec
                key = (op, new_ch, payload)
                other = self.hashcons.get(key)
                if other is not None:
                    if self.union(ec, self.eclass[other]):
                        merged = True
                    continue
                self.hashcons[key] = nid
                self.live.add(nid)
            self.reindex()
            # Drop exact vectors that are no longer at a root, and make sure
            # every root still has one.
            canon_exact = {}
            for ec, vec in self.exact.items():
                root = self.find(ec)
                canon_exact.setdefault(root, vec)
            self.exact = canon_exact
            self._clean = True
            if not merged:
                break
        self._clean = True
        self.peak_nodes = max(self.peak_nodes, self.n_nodes)

    # Matching and application --------------------------------------------
    def _match_at(self, pat: Pattern, eclass: int) -> list[dict]:
        eclass = self.find(eclass)
        if pat.kind == "var":
            return [{pat.name: eclass}]
        if pat.kind == "const":
            out = []
            for nid in self.class_nodes.get(eclass, []):
                if self.op[nid] == "Const" and float(self.payload[nid]) == pat.value:
                    out.append({})
            return out
        out = []
        for nid in self.class_nodes.get(eclass, []):
            if self.op[nid] != pat.op or len(self.children[nid]) != len(pat.args):
                continue
            substs = [{}]
            failed = False
            for child_pat, child_ec in zip(pat.args, self.children[nid]):
                child_substs = self._match_at(child_pat, child_ec)
                if not child_substs:
                    failed = True
                    break
                substs = _join_substs(self, substs, child_substs)
                if not substs:
                    failed = True
                    break
            if not failed:
                out.extend(substs)
            if len(out) >= ENUM_CAP:
                break
        return out

    def _pattern_class(self, pat: Pattern, subst: dict) -> int | None:
        """E-class of ``pat`` if it is already represented, else ``None``.

        Used to drop matches whose right-hand side is already equivalent to the
        matched class. Those matches are not pending work: applying them does
        not change the e-graph.
        """
        if pat.kind == "var":
            return self.find(subst[pat.name])
        if pat.kind == "const":
            return self._lookup("Const", (), float(pat.value))
        kids = []
        for arg in pat.args:
            ec = self._pattern_class(arg, subst)
            if ec is None:
                return None
            kids.append(ec)
        return self._lookup(pat.op, tuple(kids), None)

    def _lookup(self, op: str, children: tuple, payload) -> int | None:
        key = (op, tuple(self.find(c) for c in children), payload)
        nid = self.hashcons.get(key)
        if nid is None or nid not in self.live:
            return None
        return self.find(self.eclass[nid])

    def match_rule(self, rule: Rule, cap: int = ENUM_CAP, productive: bool = True) -> list[Match]:
        if not self._clean:
            self.rebuild()
        pat = rule.lhs
        if pat.kind != "op":
            raise ValueError("rule LHS must be an operator pattern")
        hits: list[Match] = []
        for nid in self.op_nodes.get(pat.op, []):
            if len(self.children[nid]) != len(pat.args):
                continue
            substs = [{}]
            failed = False
            for child_pat, child_ec in zip(pat.args, self.children[nid]):
                child_substs = self._match_at(child_pat, child_ec)
                if not child_substs:
                    failed = True
                    break
                substs = _join_substs(self, substs, child_substs)
                if not substs:
                    failed = True
                    break
            if failed:
                continue
            ec = self.find(self.eclass[nid])
            for subst in substs:
                if rule.condition is not None and not rule.condition(self, subst):
                    continue
                if productive:
                    rhs_ec = self._pattern_class(rule.rhs, subst)
                    if rhs_ec is not None and self.find(rhs_ec) == ec:
                        continue
                hits.append(Match(rule, ec, subst))
                if len(hits) >= cap:
                    return hits
        return hits

    def _instantiate(self, pat: Pattern, subst: dict) -> int:
        if pat.kind == "var":
            return self.find(subst[pat.name])
        if pat.kind == "const":
            return self.add_enode("Const", (), payload=float(pat.value))
        kids = tuple(self._instantiate(a, subst) for a in pat.args)
        return self.add_enode(pat.op, kids)

    def apply_matches(self, matches: list[Match], limit: int) -> int:
        """Apply ``limit`` matches, then rebuild. Returns how many were applied."""
        applied = 0
        for m in matches[: max(0, limit)]:
            rhs_ec = self._instantiate(m.rule.rhs, m.subst)
            self.union(m.eclass, rhs_ec)
            applied += 1
            if self.node_budget is not None and self.peak_nodes > self.node_budget:
                break
        self.rebuild()
        return applied

    def apply_rules(self, rules: list[Rule], rho: float, cap: int = ENUM_CAP) -> tuple[int, int]:
        """Apply one rule group under relative effort ``rho``.

        Returns ``(pending, applied)``. ``pending`` is the pre-truncation
        match count. ``rho == inf`` applies every enumerated match; otherwise
        the cap is ``ceil(rho * pending)`` and at least one when pending > 0.
        """
        matches: list[Match] = []
        for rule in rules:
            if len(matches) >= cap:
                break
            matches.extend(self.match_rule(rule, cap=cap - len(matches)))
        pending = len(matches)
        if pending == 0:
            self.rebuild()
            return 0, 0
        if rho == float("inf"):
            limit = pending
        else:
            limit = max(1, int(np.ceil(float(rho) * pending)))
        limit = min(limit, pending)
        applied = self.apply_matches(matches, limit)
        return pending, applied

    def pending_counts(self, rules_by_group: dict[str, list[Rule]], cap: int = ENUM_CAP) -> dict[str, int]:
        return {g: len(self._matches_for(rs, cap)) for g, rs in rules_by_group.items()}

    def _matches_for(self, rules: list[Rule], cap: int) -> list[Match]:
        matches: list[Match] = []
        for rule in rules:
            if len(matches) >= cap:
                break
            matches.extend(self.match_rule(rule, cap=cap - len(matches)))
        return matches

    # Extraction -----------------------------------------------------------
    def extract(self, root: int | None = None, passes: int = 24) -> tuple[float, dict[int, int]]:
        """Greedy local bits-of-error extraction.

        Each e-class chooses the enode whose float32 evaluation is closest to
        that class's float64 value. This is a heuristic: it need not be
        monotone in the root cost. Returns ``(root_bits, choice)``.
        """
        if not self._clean:
            self.rebuild()
        root = self.find(self.root if root is None else root)
        values: dict[int, np.ndarray] = {}
        err: dict[int, float] = {}
        choice: dict[int, int] = {}
        for ec, nids in self.class_nodes.items():
            if self.find(ec) not in self.exact:
                continue
            target = self._exact(ec)
            for nid in nids:
                op = self.op[nid]
                if op == "Var":
                    vec = np.asarray(self.literal[nid], dtype=np.float32)
                elif op == "Const":
                    vec = np.full(self.n_samples, np.float32(self.payload[nid]), dtype=np.float32)
                else:
                    continue
                e = bits_error(vec, target)
                prev = err.get(ec)
                if prev is None or e < prev - 1e-9:
                    values[ec] = vec
                    err[ec] = e
                    choice[ec] = nid
        for _ in range(passes):
            changed = False
            for ec, nids in self.class_nodes.items():
                if self.find(ec) not in self.exact:
                    continue
                target = self._exact(ec)
                for nid in nids:
                    if self.op[nid] in ("Var", "Const"):
                        continue
                    kids = self.children[nid]
                    if any(self.find(c) not in values for c in kids):
                        continue
                    vecs = [values[self.find(c)] for c in kids]
                    approx = _eval32(self.op[nid], vecs, self.payload[nid], self.n_samples)
                    e = bits_error(approx, target)
                    prev = err.get(ec)
                    if prev is None or e < prev - 1e-9:
                        values[ec] = approx
                        err[ec] = e
                        choice[ec] = nid
                        changed = True
            if not changed:
                break
        if root not in err:
            return MAX_BITS_FALLBACK, choice
        return float(err[root]), choice

    def extract_tree_and_dag(self, root: int | None = None) -> tuple[int, int, dict[int, int]]:
        """Bottom-up minimum tree-cost extraction and the DAG cost of that term.

        Returns ``(tree_cost, class_additive_cost, choice)``. Used to show that
        greedy tree-cost extraction is not monotone.
        """
        root = self.find(self.root if root is None else root)
        tree = {ec: 10**9 for ec in self.class_nodes}
        choice: dict[int, int] = {}
        for _ in range(max(8, len(self.class_nodes) + 2)):
            changed = False
            for ec, nids in self.class_nodes.items():
                for nid in nids:
                    kids = [self.find(c) for c in self.children[nid]]
                    if any(tree.get(c, 10**9) >= 10**9 for c in kids):
                        continue
                    # A self-loop would not strictly decrease; skip it.
                    if any(c == ec for c in kids):
                        continue
                    c = 1 + sum(tree[k] for k in kids)
                    if c < tree[ec]:
                        tree[ec] = c
                        choice[ec] = nid
                        changed = True
            if not changed:
                break
        dag = _dag_cost(self, choice, root, set())
        return int(tree.get(root, 10**9)), int(dag), choice

    def term_from_choice(self, choice: dict[int, int], root: int | None = None, fuel: int = 64) -> Term | None:
        root = self.find(self.root if root is None else root)

        def rec(ec: int, fuel: int, seen: set[int]) -> Term | None:
            if fuel < 0 or ec in seen or ec not in choice:
                return None
            nid = choice[ec]
            op = self.op[nid]
            if op == "Var":
                return Term("Var", (self.payload[nid],))
            if op == "Const":
                return Term("Const", (float(self.payload[nid]),))
            seen = seen | {ec}
            kids = []
            for c in self.children[nid]:
                t = rec(self.find(c), fuel - 1, seen)
                if t is None:
                    return None
                kids.append(t)
            return Term(op, tuple(kids))

        return rec(root, fuel, set())

    def structural_features(self, root: int | None = None) -> dict[str, float]:
        """Identity features: operator histogram, root depth, mean arity, leaf fraction."""
        root = self.find(self.root if root is None else root)
        hist = {op: 0 for op in ("Add", "Sub", "Mul", "Div", "Const", "Var")}
        arity_sum = 0
        leaves = 0
        n = max(1, self.n_nodes)
        for nid in self.live:
            hist[self.op[nid]] = hist.get(self.op[nid], 0) + 1
            arity_sum += len(self.children[nid])
            if self.op[nid] in ("Var", "Const"):
                leaves += 1
        depth = _root_depth(self, root)
        return {
            "hist": {k: hist.get(k, 0) / n for k in ("Add", "Sub", "Mul", "Div", "Const", "Var")},
            "root_depth": float(depth),
            "mean_arity": arity_sum / n,
            "leaf_fraction": leaves / n,
        }


MAX_BITS_FALLBACK = 24.0


def _join_substs(g: EGraph, left: list[dict], right: list[dict]) -> list[dict]:
    out = []
    for a in left:
        for b in right:
            merged = dict(a)
            good = True
            for k, v in b.items():
                fv = g.find(v)
                if k in merged and g.find(merged[k]) != fv:
                    good = False
                    break
                merged[k] = fv
            if good:
                out.append(merged)
    return out


def _eval32(op: str, vecs: list[np.ndarray], payload, n_samples: int) -> np.ndarray:
    if op == "Var":
        # ``vecs`` is empty; the float32 value of a variable is the variable.
        raise RuntimeError("variable extraction must be seeded from exact samples")
    if op == "Const":
        return np.full(n_samples, np.float32(payload), dtype=np.float32)
    return np.asarray(apply_op(op, vecs, np.float32), dtype=np.float32)


def _root_depth(g: EGraph, root: int) -> int:
    """Length of a shortest cycle-free term at ``root``."""
    best = {ec: 10**6 for ec in g.class_nodes}
    best[root] = 10**6
    # Leaves first.
    for ec, nids in g.class_nodes.items():
        for nid in nids:
            if g.op[nid] in ("Var", "Const"):
                best[ec] = 1
    for _ in range(max(4, len(g.class_nodes) + 1)):
        changed = False
        for ec, nids in g.class_nodes.items():
            for nid in nids:
                kids = [g.find(c) for c in g.children[nid]]
                if any(best.get(c, 10**6) >= 10**6 for c in kids):
                    continue
                if any(c == ec for c in kids):
                    continue
                d = 1 + (max((best[c] for c in kids), default=0))
                if d < best[ec]:
                    best[ec] = d
                    changed = True
        if not changed:
            break
    d = best.get(root, 1)
    return int(d if d < 10**6 else 1)


def _dag_cost(g: EGraph, choice: dict[int, int], ec: int, seen: set[int]) -> int:
    ec = g.find(ec)
    if ec in seen:
        return 0
    if ec not in choice:
        return 0
    seen.add(ec)
    nid = choice[ec]
    total = 1
    for c in g.children[nid]:
        total += _dag_cost(g, choice, c, seen)
    return total
