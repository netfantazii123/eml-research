"""
ga.py — the GAME-phase search with islands and restarts, at a fixed budget.

One engine covers every variant of this study, so that variants differ only in
how the SAME number of evaluations is organised:

    islands        I sub-populations of size P/I that breed separately.
                   Every `migrate_every` generations the best `migrants` of
                   island i replace the worst of island i+1 (ring).
                   migrate_every=0 means isolated islands.
    segments       R sequential restarts: the generations are cut into R equal
                   segments, the population is re-seeded at the start of each,
                   the mutation intensity anneals again inside each segment.
    restart_stale  restart (re-seed) when the VAL best has not improved for S
                   generations, instead of stopping (baseline patience).
    games          TRAIN episodes per individual per generation. P*games is
                   the per-generation cost, so P=30, games=8 costs the same as
                   P=60, games=4.

Fixed between variants: TRAIN episodes per generation (P*games), number of
generations, the TRAIN seed schedule (generation g plays the same TRAIN seeds
in every variant and every GA seed: common random numbers), the VAL pool and
the rule "the generation champion is re-scored on VAL, the returned tree is
the best BY VAL". Every episode played is counted (train_episodes,
val_episodes) and written to the result, so the budget is checked, not assumed.

The baseline (variant 'base') reproduces medium_tasks.game.game_phase exactly
(a test checks this): one island, one segment, patience 15.

Problem interface (duck-typed):
    problem.score_population(trees, seeds) -> np.ndarray (P,)   mean return
    problem.score_val(tree)                -> float              mean on VAL
    problem.train_seeds(gen, n)            -> list[int]
    problem.val_games                       int, VAL episodes per new tree
Checkpoint: after every generation the whole state is written atomically
(tmp + os.replace) to `ckpt_path`; run() resumes from it if it exists.
"""

from __future__ import annotations

import math
import os
import random

import numpy as np

from emlcore import Node, search
from emlcore.checkpoint import (atomic_write_json, python_rng_state, read_json,
                                set_python_rng_state)

CKPT_VERSION = 1


def _np_legacy_state():
    s = np.random.get_state()
    return [s[0], s[1].tolist(), int(s[2]), int(s[3]), float(s[4])]


def _np_legacy_set(s):
    np.random.set_state((s[0], np.array(s[1], dtype=np.uint32), s[2], s[3], s[4]))


class Variant(dict):
    """population, generations, games, elitism, islands, migrate_every,
    migrants, segments, restart_stale, patience."""

    DEFAULTS = dict(population=60, generations=40, games=4, elitism=6,
                    islands=1, migrate_every=0, migrants=2, segments=1,
                    restart_stale=0, patience=15, seed_intensity=0.7,
                    val_all=False, budget=0)

    def __init__(self, **kw):
        bad = set(kw) - set(self.DEFAULTS)
        if bad:
            raise ValueError(f'unknown variant keys {bad}')
        super().__init__({**self.DEFAULTS, **kw})


VARIANTS = {
    # the current search, as used in CONTROLS.md (early stop after 15 stale gens)
    'base':      Variant(),
    # the same, but it spends the whole budget (no early stop)
    'base_full': Variant(patience=0),
    # 4 islands of 15, ring migration of 2 every 5 generations
    'isl4':      Variant(islands=4, migrate_every=5, patience=0),
    # 4 isolated islands of 15: 4 independent small runs, picked by VAL
    'isl4_iso':  Variant(islands=4, migrate_every=0, patience=0),
    # 2 islands of 30, migration every 5
    'isl2':      Variant(islands=2, migrate_every=5, patience=0),
    # 2 restarts of 20 generations, pop 60
    'rst2':      Variant(segments=2, patience=0),
    # 4 restarts of 10 generations
    'rst4':      Variant(segments=4, patience=0),
    # restart when VAL is stale for 10 gens (uses the budget the baseline drops)
    'rst_stale': Variant(restart_stale=10, patience=0),
    # less fitness noise: pop 30 x 8 games (same episodes per generation)
    'g8':        Variant(population=30, games=8, elitism=3, patience=0),
    # islands + less noise
    # isolated islands, but EVERY island's champion is re-scored on VAL (not
    # only the overall train champion); VAL episodes count against the same
    # total budget as base_full (10 100 episodes), so it gets fewer generations
    'isl4_iso_v': Variant(islands=4, migrate_every=0, patience=0, val_all=True,
                          budget=10_100, generations=60),
    'isl4_g8':   Variant(population=30, games=8, elitism=3, islands=4,
                         migrate_every=5, patience=0),
}


def for_game(name, games, patience):
    """A variant rescaled to a game whose baseline plays `games` episodes per
    individual and stops after `patience` stale generations: the doubled-games
    variants (pop/2, 2x games) keep the same episodes per generation."""
    v = dict(VARIANTS[name])
    v['games'] = games * (2 if v['games'] == 8 else 1)
    if v['patience']:
        v['patience'] = patience
    return Variant(**v)


def _seed_pop(basis, size, seed_tree, intensity):
    if seed_tree is not None:
        return search.seed_population(basis, size, seed_tree=seed_tree,
                                      intensity=intensity)
    return search.seed_population(basis, size, max_depth=3)


def run(problem, basis, seed_tree, variant: Variant, *, ckpt_path=None,
        verbose=False, stop_after=None):
    """Returns {'best_tree', 'best_val', 'history', 'generations_run',
    'train_episodes', 'val_episodes', 'restarts'}. stop_after=g raises
    SystemExit after generation g (used by the kill/resume test)."""
    V = variant
    I = V['islands']
    sizes = [V['population'] // I + (1 if i < V['population'] % I else 0)
             for i in range(I)]
    elit = [max(1, round(V['elitism'] * s / V['population'])) for s in sizes]
    G, games = V['generations'], V['games']
    seg_len = math.ceil(G / V['segments'])

    st = None
    if ckpt_path and os.path.exists(ckpt_path):
        st = read_json(ckpt_path)
        saved = {**Variant.DEFAULTS, **st.get('variant', {})}   # older ckpts lack new keys
        if saved != dict(V) or st.get('version') != CKPT_VERSION:
            raise RuntimeError(f'checkpoint {ckpt_path} is for another variant')
    if st is not None:
        isl = [[Node.from_dict(d, basis) for d in pop] for pop in st['islands']]
        best_tree = (Node.from_dict(st['best_tree'], basis)
                     if st['best_tree'] is not None else None)
        best_val, stale, hist = st['best_val'], st['stale'], st['history']
        gen0, seg_start = st['gen'], st['seg_start']
        restarts, tr_ep, va_ep = st['restarts'], st['train_episodes'], st['val_episodes']
        val_cache = st['val_cache']
        set_python_rng_state(st['py_rng'])
        _np_legacy_set(st['np_rng'])
        done = st.get('done', False)
        if done:
            return _result(best_tree, best_val, hist, tr_ep, va_ep, restarts)
    else:
        # Island 0 is drawn first with the full-size call when I == 1, so the
        # random stream matches medium_tasks.game.game_phase exactly.
        isl = [_seed_pop(basis, s, seed_tree, V['seed_intensity']) for s in sizes]
        best_tree, best_val, stale, hist = None, -math.inf, 0, []
        gen0, seg_start, restarts, tr_ep, va_ep = 0, 0, 0, 0, 0
        val_cache = {}

    def val(t):
        nonlocal va_ep
        k = t.key()
        if k not in val_cache:
            val_cache[k] = float(problem.score_val(t))
            va_ep += problem.val_games
        return val_cache[k]

    # medium tasks: the seed formula is itself a candidate (game_phase does
    # this); Tetris' evolve_ingame does not, distill() compares afterwards.
    if (st is None and seed_tree is not None
            and getattr(problem, 'seed_is_candidate', True)):
        best_tree, best_val = seed_tree.clone(), val(seed_tree)

    def save(gen, done=False):
        if not ckpt_path:
            return
        atomic_write_json(ckpt_path, {
            'version': CKPT_VERSION, 'variant': dict(V), 'gen': gen,
            'seg_start': seg_start, 'done': done,
            'islands': [[t.to_dict() for t in pop] for pop in isl],
            'best_tree': best_tree.to_dict() if best_tree is not None else None,
            'best_val': best_val, 'stale': stale, 'history': hist,
            'restarts': restarts, 'train_episodes': tr_ep, 'val_episodes': va_ep,
            'val_cache': val_cache, 'py_rng': python_rng_state(),
            'np_rng': _np_legacy_state()})

    for gen in range(gen0, G):
        if V['budget'] and tr_ep + va_ep + sum(len(p) for p in isl) * games > V['budget']:
            save(gen, done=True)
            break
        seeds = problem.train_seeds(gen, games)
        allp = [t for pop in isl for t in pop]
        f = np.asarray(problem.score_population(allp, seeds), dtype=np.float64)
        tr_ep += len(allp) * games
        f = np.where(np.isfinite(f), f, -np.inf)
        fits, k = [], 0
        for i, pop in enumerate(isl):
            fi = f[k:k + len(pop)]; k += len(pop)
            order = np.argsort(-fi, kind='stable')
            isl[i] = [pop[j] for j in order]
            fits.append([float(fi[j]) for j in order])
        # generation champion: best TRAIN score over all islands (the islands
        # play the same TRAIN seeds, so their scores are comparable)
        if V['val_all']:
            vals = [val(pop[0]) for pop in isl]
            ci = int(np.argmax(vals))
            champ, v = isl[ci][0], vals[ci]
        else:
            ci = int(np.argmax([fl[0] for fl in fits]))
            champ = isl[ci][0]
            v = val(champ)
        hist.append({'gen': gen, 'train': fits[ci][0], 'val': v,
                     'island': ci})
        if verbose:
            print(f'    gen {gen:2d} train {fits[ci][0]:9.2f} val {v:9.2f} '
                  f'isl {ci}', flush=True)
        if v > best_val:
            best_tree, best_val, stale = champ.clone(), v, 0
        else:
            stale += 1
            if V['patience'] and stale >= V['patience']:
                save(gen + 1, done=True)
                break
        # restart?
        restart = False
        if V['segments'] > 1 and (gen + 1) % seg_len == 0 and gen + 1 < G:
            restart = True
        if V['restart_stale'] and stale >= V['restart_stale'] and gen + 1 < G:
            restart = True
        if restart:
            restarts += 1
            seg_start, stale = gen + 1, 0
            isl = [_seed_pop(basis, s, seed_tree, V['seed_intensity']) for s in sizes]
            save(gen + 1)
            if stop_after is not None and gen >= stop_after:
                raise SystemExit(f'stopped after gen {gen}')
            continue
        span = (seg_len if V['segments'] > 1 else
                (G - seg_start if V['restart_stale'] else
                 (min(G, V['budget'] // (V['population'] * games))
                  if V['budget'] else G)))
        lg = gen - seg_start
        intensity = max(0.15, 1.0 - lg / (span * 0.8))
        fresh = None
        if seed_tree is not None:
            def fresh(b=basis, it=intensity):
                return search.mutate_tree(seed_tree, b, intensity=it)
        new = []
        bkw = getattr(problem, 'breed_kw', {})
        for i, pop in enumerate(isl):
            new.append(search.breed(pop, fits[i], basis, size=sizes[i],
                                    elitism=elit[i], intensity=intensity,
                                    fresh=fresh, **bkw))
        if I > 1 and V['migrate_every'] and (gen + 1) % V['migrate_every'] == 0:
            m = V['migrants']
            # the sorted parents' best replace the tail of the next island
            for i in range(I):
                src = isl[i][:m]
                dst = new[(i + 1) % I]
                dst[len(dst) - m:] = [t.clone() for t in src]
        isl = new
        save(gen + 1)
        if stop_after is not None and gen >= stop_after:
            raise SystemExit(f'stopped after gen {gen}')
    else:
        save(G, done=True)
    return _result(best_tree, best_val, hist, tr_ep, va_ep, restarts)


def _result(best_tree, best_val, hist, tr_ep, va_ep, restarts):
    return {'best_tree': best_tree, 'best_val': best_val, 'history': hist,
            'generations_run': len(hist), 'train_episodes': tr_ep,
            'val_episodes': va_ep, 'restarts': restarts}
