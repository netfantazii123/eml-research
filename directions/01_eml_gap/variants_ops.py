"""
variants_ops.py — diagnostic operator variants, registered at run time in
emlcore.basis.BASES (the file itself is not edited, defaults stay as they are).

eml(x, y) = exp(x) - ln|y| sees its right child only through ln|.|, an EVEN
function: whatever sign the right subtree carries is erased. Half of every
EML tree is sign-blind. The variants test whether that is what costs EML:
  eml_odd   exp(x) - sign(y) * ln(1 + |y|)      odd, continuous at 0
  eml_slog  exp(x) - sign(y) * ln(|y| + eps)    odd, the same log away from 0
These are NOT the thesis operator; they are controls that locate the loss.
"""
import math

import numpy as np

from emlcore import basis as B


def _make(name, f_b, f_s, text):
    helper = ''
    return B.Op(name=name, arity=2, batch=f_b, scalar=f_s, text=text + "({0}, {1})",
                c_expr=f"{name}_op({{0}}, {{1}})", c_helpers=())


def ops(eps=1e-10, clamp=10.0):
    def odd_b(x, y):
        return np.exp(np.clip(x, -clamp, clamp)) - np.sign(y) * np.log1p(np.abs(y))

    def odd_s(x, y):
        xc = max(-clamp, min(clamp, x))
        return math.exp(xc) - math.copysign(math.log1p(abs(y)), y) if y != 0 else math.exp(xc)

    def slog_b(x, y):
        return np.exp(np.clip(x, -clamp, clamp)) - np.sign(y) * np.log(np.abs(y) + eps)

    def slog_s(x, y):
        xc = max(-clamp, min(clamp, x))
        s = 1.0 if y > 0 else (-1.0 if y < 0 else 0.0)
        return math.exp(xc) - s * math.log(abs(y) + eps)
    return {'eml_odd': _make('eml_odd', odd_b, odd_s, 'emlo'),
            'eml_slog': _make('eml_slog', slog_b, slog_s, 'emls')}


def register():
    O = ops()
    for name, op in O.items():
        def factory(n_vars, var_names=(), *, max_depth=7, epsilon=1e-10,
                    clamp=10.0, max_nodes=None, _op=op, _n=name):
            return B.Basis(name=_n, ops=(_op,), n_vars=n_vars,
                           var_names=tuple(var_names), max_depth=max_depth,
                           max_nodes=max_nodes)
        B.BASES[name] = factory
    # metrics: one exp and one log per node, like eml
    from emlcore import metrics as M
    for name in O:
        M.TRANSCENDENTAL_CALLS[name] = ('exp', 'log')
        M.ARITH_PER_OP[name] = 6
