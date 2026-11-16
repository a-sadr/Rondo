"""Rewrite rules grouped the way Rondo schedules them.

The six groups are expanding rules (associativity, commutativity,
distributivity), the unlocking re-association that moves a subtrahend next
to its match, and the harvesting rules (identities and cancellation). The
rules below are the arithmetic subset of that grouping. Domain authors reuse
:func:`rules_by_group` with their own :class:`rondo.egraph.Rule` list.
"""

from __future__ import annotations

import numpy as np

from rondo.egraph import Pattern, Rule

# Paper order. The stop action is not a group; the policy adds it on top.
GROUPS = (
    "associativity",
    "commutativity",
    "distributivity",
    "reassoc",
    "identities",
    "cancellation",
)

EXPANDING = ("associativity", "commutativity", "distributivity")
HARVESTING = ("identities", "cancellation")

_V = Pattern.var
_K = Pattern.const
_O = Pattern.op_pat


def _div_safe(name: str):
    def cond(graph, subst) -> bool:
        vec = graph._exact(subst[name])
        return bool(np.all(np.isfinite(vec) & (np.abs(vec) > 1e-12)))

    return cond


def _binary_rules() -> list[Rule]:
    a, b, c = _V("?a"), _V("?b"), _V("?c")
    zero, one = _K(0.0), _K(1.0)
    rules = [
        # Associativity. Both directions, so a chain can be re-parenthesized
        # without relying on commutativity.
        Rule("assoc-add-l", "associativity", _O("Add", _O("Add", a, b), c), _O("Add", a, _O("Add", b, c))),
        Rule("assoc-add-r", "associativity", _O("Add", a, _O("Add", b, c)), _O("Add", _O("Add", a, b), c)),
        Rule("assoc-mul-l", "associativity", _O("Mul", _O("Mul", a, b), c), _O("Mul", a, _O("Mul", b, c))),
        Rule("assoc-mul-r", "associativity", _O("Mul", a, _O("Mul", b, c)), _O("Mul", _O("Mul", a, b), c)),
        # Commutativity. One direction is an involution; the e-graph keeps both.
        Rule("comm-add", "commutativity", _O("Add", a, b), _O("Add", b, a)),
        Rule("comm-mul", "commutativity", _O("Mul", a, b), _O("Mul", b, a)),
        # Distributivity, both directions. This is the explosion source: once
        # it interacts with associativity and commutativity the match set grows
        # much faster than the harvesting rules can pay for.
        Rule("dist-mul-add-f", "distributivity", _O("Mul", a, _O("Add", b, c)), _O("Add", _O("Mul", a, b), _O("Mul", a, c))),
        Rule("dist-mul-add-b", "distributivity", _O("Add", _O("Mul", a, b), _O("Mul", a, c)), _O("Mul", a, _O("Add", b, c))),
        Rule("dist-mul-sub-f", "distributivity", _O("Mul", a, _O("Sub", b, c)), _O("Sub", _O("Mul", a, b), _O("Mul", a, c))),
        Rule("dist-mul-sub-b", "distributivity", _O("Sub", _O("Mul", a, b), _O("Mul", a, c)), _O("Mul", a, _O("Sub", b, c))),
        Rule("dist-add-mul-f", "distributivity", _O("Mul", _O("Add", b, c), a), _O("Add", _O("Mul", b, a), _O("Mul", c, a))),
        Rule("dist-add-mul-b", "distributivity", _O("Add", _O("Mul", b, a), _O("Mul", c, a)), _O("Mul", _O("Add", b, c), a)),
        # Unlocking. (- (+ a b) c) slides the subtraction onto one addend so
        # that cancellation can see (- x x). Neither rule alone deletes the
        # large term; identities and cancellation do that on later steps.
        Rule("reassoc-right", "reassoc", _O("Sub", _O("Add", a, b), c), _O("Add", b, _O("Sub", a, c))),
        Rule("reassoc-left", "reassoc", _O("Sub", _O("Add", a, b), c), _O("Add", a, _O("Sub", b, c))),
        # Identities. Sound without side conditions on this signature.
        Rule("id-add-0", "identities", _O("Add", a, zero), a),
        Rule("id-0-add", "identities", _O("Add", zero, a), a),
        Rule("id-mul-1", "identities", _O("Mul", a, one), a),
        Rule("id-1-mul", "identities", _O("Mul", one, a), a),
        Rule("id-mul-0", "identities", _O("Mul", a, zero), zero),
        Rule("id-0-mul", "identities", _O("Mul", zero, a), zero),
        Rule("id-sub-0", "identities", _O("Sub", a, zero), a),
        Rule("id-div-1", "identities", _O("Div", a, one), a),
        # Cancellation. The payoff rules: cost falls when these fire on a
        # subtrahend that re-association has placed next to its match.
        Rule("cancel-sub", "cancellation", _O("Sub", a, a), zero),
        Rule("cancel-div", "cancellation", _O("Div", a, a), one, condition=_div_safe("?a")),
    ]
    return rules


def all_rules() -> list[Rule]:
    return _binary_rules()


def rules_by_group(rules: list[Rule] | None = None) -> dict[str, list[Rule]]:
    rules = all_rules() if rules is None else rules
    grouped = {g: [] for g in GROUPS}
    for rule in rules:
        if rule.group not in grouped:
            grouped[rule.group] = []
        grouped[rule.group].append(rule)
    return grouped


# Relative effort levels: fractions of the pending match set.
EFFORTS = (0.1, 1.0 / 3.0, 1.0, float("inf"))
N_EFFORTS = len(EFFORTS)
STOP_INDEX = len(GROUPS)  # group head has len(GROUPS) + 1 choices
N_ACTIONS = len(GROUPS) * N_EFFORTS + 1


def decode_action(action: int) -> tuple[int, int]:
    """Return ``(group_index, effort_index)``. Group ``STOP_INDEX`` is stop."""
    if action < 0 or action >= N_ACTIONS:
        raise ValueError(action)
    if action == N_ACTIONS - 1:
        return STOP_INDEX, 0
    return divmod(action, N_EFFORTS)


def encode_action(group: int, effort: int) -> int:
    if group == STOP_INDEX:
        return N_ACTIONS - 1
    return group * N_EFFORTS + effort
