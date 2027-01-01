"""
common.py — pieces shared by the Tetris and Flappy runners of direction 1.

The semantics are those of gap_game.py (the medium-task reference): the same
(1+1)-ES on all constants with the 1.5 / 0.8 step-size rule and a per-formula
step size that survives across generations, the same group-argmax fidelity,
the same linear annealing of the fidelity weight. gap_game.py itself is not
imported, so a job queue running medium tasks can keep using it untouched.
"""

from __future__ import annotations

import json
import os
import random

import numpy as np

from emlcore import search

CONST = {'m': 4, 'steps': 6, 'sigma': 0.3}
MIXED = {'lam': 0.5, 'anneal': 0.5}

# The variants of both games. basis: formula language; oracle: DATA phase
# warm start (False = GAME phase from random trees); const / mixed: options.
VARIANTS = {
    'eml':              dict(basis='eml', oracle=True),
    'classic':          dict(basis='classic', oracle=True),
    'nooracle_eml':     dict(basis='eml', oracle=False),
    'nooracle_classic': dict(basis='classic', oracle=False),
    'eml_const':        dict(basis='eml', oracle=True, const=CONST),
    'classic_const':    dict(basis='classic', oracle=True, const=CONST),
    'eml_mixed':        dict(basis='eml', oracle=True, mixed=MIXED),
    'classic_mixed':    dict(basis='classic', oracle=True, mixed=MIXED),
    'eml_const_mixed':  dict(basis='eml', oracle=True, const=CONST, mixed=MIXED),
    'classic_const_mixed': dict(basis='classic', oracle=True, const=CONST, mixed=MIXED),
    'eml_mixed_fixed':  dict(basis='eml', oracle=True, mixed={'lam': 0.5, 'anneal': None}),
}


def atomic_write_json(path, obj, **kw):
    """tmp + fsync + replace: a power cut leaves the old file or the new one."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp = path + f'.tmp{os.getpid()}'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, **kw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def rng_dump():
    st = random.getstate()
    nst = np.random.get_state()
    return {'py': [st[0], list(st[1]), st[2]],
            'np': [nst[0], nst[1].tolist(), int(nst[2]), int(nst[3]),
                   float(nst[4])]}


def rng_load(d):
    py = d['py']
    random.setstate((py[0], tuple(py[1]), py[2]))
    n = d['np']
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3],
                         n[4]))


def lam_schedule(mixed, generations):
    """lam(g) for GAME generation g = 0..generations-1 (0 when mixed is off)."""
    if not mixed:
        return lambda g: 0.0
    lam0 = float(mixed['lam'])
    anneal = mixed.get('anneal')
    if anneal is None:
        return lambda g: lam0
    return lambda g: lam0 * max(0.0, 1.0 - g / (anneal * generations))


def group_fidelity_fn(X, T, groups, max_groups=2000, seed=0):
    """fid(tree) -> share of oracle decisions (groups) whose argmax the tree
    matches. Same code as gap_game.group_fidelity_fn; groups must be
    contiguous. Memoised by tree key (a pure function of the tree)."""
    g = np.asarray(groups)
    uniq = np.unique(g)
    if len(uniq) > max_groups:
        keep = np.isin(g, np.random.default_rng(seed).choice(
            uniq, max_groups, replace=False))
        X, T, g = X[keep], T[keep], g[keep]
    X = np.ascontiguousarray(X, dtype=np.float64)
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    lens = np.diff(np.r_[starts, len(g)])
    Kmax = int(lens.max())
    G = len(starts)
    idx = np.full((G, Kmax), -1)
    for i, (s, l) in enumerate(zip(starts, lens)):
        idx[i, :l] = np.arange(s, s + l)
    mask = idx >= 0
    Tp = np.where(mask, np.asarray(T)[np.maximum(idx, 0)], -np.inf)
    t_arg = Tp.argmax(1)
    memo = {}

    def fid(tree):
        k = tree.key()
        if k not in memo:
            with np.errstate(all='ignore'):
                v = np.asarray(tree.evaluate_batch(X), dtype=np.float64)
            v = np.where(np.isfinite(v), v, -np.inf)
            P = np.where(mask, v[np.maximum(idx, 0)], -np.inf)
            val = float(np.mean(P.argmax(1) == t_arg))
            if len(memo) > 50_000:
                memo.clear()
            memo[k] = val
        return memo[k]
    fid.n_groups = G
    return fid


def binary_fidelity_fn(X, T, max_rows=2000, seed=0, threshold=0.5):
    """fid(tree) for a binary-action game (Flappy): share of oracle decisions
    (target > threshold = flap) the tree repeats (output > threshold, a
    non-finite output = no flap, as EMLAgent.get_action)."""
    n = len(X)
    if n > max_rows:
        rows = np.sort(np.random.default_rng(seed).choice(n, max_rows,
                                                          replace=False))
        X, T = X[rows], T[rows]
    X = np.ascontiguousarray(X, dtype=np.float64)
    t_act = np.asarray(T) > threshold
    memo = {}

    def fid(tree):
        k = tree.key()
        if k not in memo:
            with np.errstate(all='ignore'):
                v = np.asarray(tree.evaluate_batch(X), dtype=np.float64)
            act = np.where(np.isfinite(v), v > threshold, False)
            val = float(np.mean(act == t_act))
            if len(memo) > 50_000:
                memo.clear()
            memo[k] = val
        return memo[k]
    fid.n_groups = len(X)
    return fid


def perturb_consts(tree, sigma, lim):
    cand = tree.clone()
    for n in search.collect_nodes(cand):
        if n.kind == 'const':
            v = n.value + random.gauss(0, sigma * (abs(n.value) + 0.1))
            n.value = max(-lim, min(lim, v))
    return cand


def has_const(tree):
    return any(n.kind == 'const' for n in search.collect_nodes(tree))


def tune_top(trees, fit, *, m, steps, sigma0, lim, sig, score, accept):
    """
    (1+1)-ES on the constants of the top m trees, in place (gap_game.py).

    trees / fit: the population and its fitness (any order; the top m are
    taken in the order a stable descending sort gives, the order both GA
    loops rank by). score(cand) -> fitness of one candidate on THIS
    generation's games. sig: per-formula step size (key -> sigma), updated in
    place. accept: [accepted, tried], updated in place. Returns the number of
    candidates scored.
    """
    order = sorted(range(len(trees)), key=lambda i: fit[i], reverse=True)
    n_scored = 0
    for j in order[:min(m, len(trees))]:
        cur, cur_f = trees[j], fit[j]
        s = sig.get(cur.key(), sigma0)
        if not has_const(cur):
            continue
        for _ in range(steps):
            cand = perturb_consts(cur, s, lim)
            f = score(cand)
            n_scored += 1
            accept[1] += 1
            if f > cur_f:
                cur, cur_f = cand, f
                accept[0] += 1
                s *= 1.5
            else:
                s *= 0.8
        trees[j], fit[j] = cur, cur_f
        sig[cur.key()] = s
    if len(sig) > 500:
        keep = {t.key() for t in trees}
        for k in [k for k in sig if k not in keep]:
            del sig[k]
    return n_scored
