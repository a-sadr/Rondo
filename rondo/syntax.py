"""Arithmetic terms for the floating-point domain."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OPS = ("Add", "Sub", "Mul", "Div", "Const", "Var")
BINARY = {"Add", "Sub", "Mul", "Div"}


@dataclass(frozen=True)
class Term:
    """A term. ``args`` holds child terms, a variable name, or a constant."""

    op: str
    args: tuple

    def size(self) -> int:
        if self.op in ("Var", "Const"):
            return 1
        return 1 + sum(a.size() for a in self.args)

    def variables(self) -> list[str]:
        if self.op == "Var":
            return [self.args[0]]
        if self.op == "Const":
            return []
        out: list[str] = []
        for a in self.args:
            for v in a.variables():
                if v not in out:
                    out.append(v)
        return out

    def eval(self, samples: dict[str, np.ndarray], dtype=np.float64) -> np.ndarray:
        if self.op == "Var":
            return np.asarray(samples[self.args[0]], dtype=dtype)
        if self.op == "Const":
            n = len(next(iter(samples.values()))) if samples else 1
            return np.full(n, self.args[0], dtype=dtype)
        xs = [a.eval(samples, dtype=dtype) for a in self.args]
        return apply_op(self.op, xs, dtype)

    def pretty(self) -> str:
        if self.op == "Var":
            return str(self.args[0])
        if self.op == "Const":
            v = self.args[0]
            if float(v).is_integer():
                return str(int(v))
            return str(v)
        sym = {"Add": "+", "Sub": "-", "Mul": "*", "Div": "/"}.get(self.op, self.op)
        return f"({self.args[0].pretty()} {sym} {self.args[1].pretty()})"


def apply_op(op: str, xs: list[np.ndarray], dtype) -> np.ndarray:
    a = np.asarray(xs[0], dtype=dtype)
    b = np.asarray(xs[1], dtype=dtype)
    # Large magnitudes are part of the float32-error workload. Overflow is a
    # numeric result, not an exceptional condition the scheduler should see.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if op == "Add":
            return a + b
        if op == "Sub":
            return a - b
        if op == "Mul":
            return a * b
        if op == "Div":
            return a / b
    raise ValueError(op)


def Var(name: str) -> Term:
    return Term("Var", (name,))


def Const(value: float) -> Term:
    return Term("Const", (float(value),))


def Add(a: Term, b: Term) -> Term:
    return Term("Add", (a, b))


def Sub(a: Term, b: Term) -> Term:
    return Term("Sub", (a, b))


def Mul(a: Term, b: Term) -> Term:
    return Term("Mul", (a, b))


def Div(a: Term, b: Term) -> Term:
    return Term("Div", (a, b))


def fold_left(op, first: Term, rest: list[Term]) -> Term:
    acc = first
    for r in rest:
        acc = Term(op, (acc, r))
    return acc
