"""
hybrid_basis.py — EML and the classic operators in one basis.

Direction 3 of the 2026-12 study: give the search both languages at once and let
it pick. Two priors are tested, because with a uniform pick over operators the
answer to "does the search keep EML?" partly measures how often EML was offered:

  hybrid     eml + add sub mul div exp log tanh, uniform over the 8 operators
             (a new operator node is EML with probability 1/8)
  hybrid_eq  the same 8 operators, EML offered as often as all classic ones
             together (probability 1/2; EML is listed 7 times in the op tuple,
             which is how search.random_op's uniform choice is weighted
             without touching emlcore)

Same numerical guards as the two original bases (the same clamp and epsilon go
to both operator factories), same depth limits, same search. emlcore itself is
not changed: importing this module registers the two names in
emlcore.basis.BASES, so every pipeline that builds its basis by name
(make_basis('hybrid', ...)) works unchanged. Workers started with 'spawn'
re-import the entry script, and every entry script of this direction imports
this module at top level, so the names exist in workers too.
"""

from __future__ import annotations

import functools

from emlcore import basis as _B

# EML listed this many times next to the 7 classic operators.
EML_WEIGHTS = {'hybrid': 1, 'hybrid_eq': 7}


def hybrid_basis(n_vars: int, var_names=(), *, max_depth: int = 7,
                 epsilon: float = 1e-10, clamp: float = 10.0,
                 max_nodes: int | None = None, eml_weight: int = 1,
                 name: str = 'hybrid') -> _B.Basis:
    eml = _B.make_eml_op(epsilon, clamp)
    ops = (eml,) * int(eml_weight) + _B.make_classic_ops(epsilon, clamp)
    return _B.Basis(name=name, ops=ops, n_vars=n_vars,
                    var_names=tuple(var_names), max_depth=max_depth,
                    max_nodes=max_nodes)


def p_eml(basis: _B.Basis) -> float:
    """Probability that a new operator node is EML (the prior of the search)."""
    return sum(o.name == 'eml' for o in basis.ops) / len(basis.ops)


def register() -> None:
    for name, w in EML_WEIGHTS.items():
        _B.BASES.setdefault(name, functools.partial(hybrid_basis, eml_weight=w,
                                                    name=name))


register()

ALL_BASES = ('eml', 'classic', 'hybrid', 'hybrid_eq')
