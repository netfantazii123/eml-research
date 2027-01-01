"""
gap_game.py — the medium-task GAME phase with the two interventions of
direction 1, plus checkpoint / resume.

With every option at its default this is medium_tasks.game.game_phase, step
for step: the same random stream, the same trees, the same result (a test
checks it against the original). The options:

  const_opt   separate constant fitting. Each generation, after the population
              is ranked, the top `m` trees get `steps` (1+1)-ES steps on ALL
              their constants at once, scored on the same TRAIN seeds as the
              population (common random numbers). To keep the budget equal,
              the population shrinks by m*steps, so every generation still
              plays exactly population x games episodes.
  mixed       mixed fitness. Fitness = normalised return + lam * fidelity,
              where fidelity is argmax agreement with the oracle on the
              DATA-phase decisions. lam is annealed linearly to 0 by
              `anneal` x generations (anneal=None keeps it constant).
              Selection of the returned tree is still by VAL return only.

Checkpoint: the whole loop state (population, counters, VAL cache, both RNGs)
is written atomically at the top of every generation. A run resumed from it is
bit-identical to one that never stopped (tests kill and resume a run).
"""

from __future__ import annotations

import json
import math
import os
import random

import numpy as np

from emlcore import search
from emlcore.node import Node
from medium_tasks import pools
from medium_tasks.game import _score_population, score_tree


def atomic_write_json(path, obj):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp = path + f'.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _rng_dump():
    st = random.getstate()
    nst = np.random.get_state()
    return {'py': [st[0], list(st[1]), st[2]],
            'np': [nst[0], nst[1].tolist(), int(nst[2]), int(nst[3]), float(nst[4])]}


def _rng_load(d):
    py = d['py']
    random.setstate((py[0], tuple(py[1]), py[2]))
    n = d['np']
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))


def group_fidelity_fn(data, max_groups=2000, seed=0):
    """fid(tree) -> share of oracle decisions whose argmax the tree matches."""
    g = data['groups']
    uniq = np.unique(g)
    if len(uniq) > max_groups:
        keep = np.isin(g, np.random.default_rng(seed).choice(uniq, max_groups,
                                                             replace=False))
        X, T, g = data['X'][keep], data['T'][keep], g[keep]
    else:
        X, T = data['X'], data['T']
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    lens = np.diff(np.r_[starts, len(g)])
    Kmax = int(lens.max())
    # pad groups into a (G, Kmax) layout once; -inf pads never win an argmax
    G = len(starts)
    idx = np.full((G, Kmax), -1)
    for i, (s, l) in enumerate(zip(starts, lens)):
        idx[i, :l] = np.arange(s, s + l)
    mask = idx >= 0
    Tp = np.where(mask, T[np.maximum(idx, 0)], -np.inf)
    t_arg = Tp.argmax(1)

    def fid(tree):
        with np.errstate(all='ignore'):
            v = np.asarray(tree.evaluate_batch(X), dtype=np.float64)
        v = np.where(np.isfinite(v), v, -np.inf)
        P = np.where(mask, v[np.maximum(idx, 0)], -np.inf)
        return float(np.mean(P.argmax(1) == t_arg))
    return fid


def _perturb_consts(tree, sigma, lim):
    cand = tree.clone()
    for n in search.collect_nodes(cand):
        if n.kind == 'const':
            v = n.value + random.gauss(0, sigma * (abs(n.value) + 0.1))
            n.value = max(-lim, min(lim, v))
    return cand


def game_phase_ext(task, basis, seed_tree=None, *, population=60,
                   generations=40, elitism=6, games=4, val_games=16,
                   patience=15, const_opt=None, mixed=None, data=None,
                   norm=None, ckpt_path=None, verbose=False):
    """See the module docstring. Returns the same dict as game_phase plus
    'episodes' (TRAIN episodes played, the budget) and 'const_accept'."""
    const_opt = dict(const_opt or {})
    m_top = int(const_opt.get('m', 0))
    steps = int(const_opt.get('steps', 0))
    sigma0 = float(const_opt.get('sigma', 0.3))
    n_tune = m_top * steps
    pop_size = population - n_tune          # equal episodes per generation
    lam0 = 0.0
    fid = None
    if mixed:
        lam0 = float(mixed['lam'])
        anneal = mixed.get('anneal')
        fid = group_fidelity_fn(data)
        lo, hi = norm                       # random / oracle return on VAL

    def lam_at(gen):
        if not mixed:
            return 0.0
        if anneal is None:
            return lam0
        return lam0 * max(0.0, 1.0 - gen / (anneal * generations))

    val_seeds = pools.VAL[:val_games]
    state = None
    if ckpt_path and os.path.exists(ckpt_path):
        with open(ckpt_path) as f:
            state = json.load(f)
    if state is not None:
        pop = [Node.from_dict(d, basis) for d in state['pop']]
        best_tree = (Node.from_dict(state['best_tree'], basis)
                     if state['best_tree'] is not None else None)
        best_val, stale, hist = state['best_val'], state['stale'], state['hist']
        val_cache = state['val_cache']
        episodes, accept = state['episodes'], state['accept']
        sig = state['sig']
        gen0 = state['gen']
        _rng_load(state['rng'])
        if state.get('done'):
            return {'best_tree': best_tree, 'best_val': best_val,
                    'history': hist, 'generations_run': len(hist),
                    'episodes': episodes, 'const_accept': accept}
    else:
        if seed_tree is not None:
            pop = search.seed_population(basis, pop_size, seed_tree=seed_tree,
                                         intensity=0.7)
        else:
            pop = search.seed_population(basis, pop_size, max_depth=3)
        val_cache = {}
        best_tree, best_val, stale, hist = None, -math.inf, 0, []
        episodes, accept, sig, gen0 = 0, [0, 0], {}, 0

    def val(t):
        k = t.key()
        if k not in val_cache:
            val_cache[k] = float(score_tree(task, t, val_seeds).mean())
        return val_cache[k]

    if state is None and seed_tree is not None:
        best_tree, best_val = seed_tree.clone(), val(seed_tree)

    def save(gen, done=False):
        if not ckpt_path:
            return
        atomic_write_json(ckpt_path, {
            'gen': gen, 'done': done, 'pop': [t.to_dict() for t in pop],
            'best_tree': best_tree.to_dict() if best_tree is not None else None,
            'best_val': best_val, 'stale': stale, 'hist': hist,
            'val_cache': val_cache, 'episodes': episodes, 'accept': accept,
            'sig': sig, 'rng': _rng_dump()})

    for gen in range(gen0, generations):
        save(gen)
        seeds = pools.slice_(pools.TRAIN, games, gen * games)
        ret = _score_population(task, pop, seeds)
        episodes += len(pop) * games
        ret = np.where(np.isfinite(ret), ret, -np.inf)
        lam = lam_at(gen)
        if lam > 0:
            f_id = np.array([fid(t) for t in pop])
            fit = (ret - lo) / (hi - lo) + lam * f_id
        else:
            fit = ret
        order = np.argsort(-fit, kind='stable')
        pop = [pop[i] for i in order]
        fit = [float(fit[i]) for i in order]
        ret = [float(ret[i]) for i in order]

        if n_tune:
            # (1+1)-ES on the constants of the top m, on THIS generation's seeds
            lim = basis.const_abs_max
            for j in range(min(m_top, len(pop))):
                k = pop[j].key()
                s = sig.get(k, sigma0)
                cur, cur_f = pop[j], fit[j]
                if not any(n.kind == 'const' for n in search.collect_nodes(cur)):
                    continue
                for _ in range(steps):
                    cand = _perturb_consts(cur, s, lim)
                    r = float(_score_population(task, [cand], seeds)[0])
                    episodes += games
                    r = r if np.isfinite(r) else -np.inf
                    f = r if lam <= 0 else (r - lo) / (hi - lo) + lam * fid(cand)
                    accept[1] += 1
                    if f > cur_f:
                        cur, cur_f = cand, f
                        accept[0] += 1
                        s *= 1.5
                    else:
                        s *= 0.8
                pop[j], fit[j] = cur, cur_f
                sig[cur.key()] = s
            order = np.argsort(-np.array(fit), kind='stable')
            pop = [pop[i] for i in order]
            fit = [fit[i] for i in order]
            if len(sig) > 500:
                keep = {t.key() for t in pop}
                sig = {k: v for k, v in sig.items() if k in keep}

        v = val(pop[0])
        hist.append({'gen': gen, 'train': fit[0], 'val': v, 'lam': lam})
        if verbose:
            print(f'    [GAME {task.name}] gen {gen:2d} train {fit[0]:9.2f} '
                  f'val {v:9.2f}', flush=True)
        if v > best_val:
            best_tree, best_val, stale = pop[0].clone(), v, 0
        else:
            stale += 1
            if stale >= patience:
                break
        intensity = max(0.15, 1.0 - gen / (generations * 0.8))
        fresh = None
        if seed_tree is not None:
            def fresh(b=basis, it=intensity):
                return search.mutate_tree(seed_tree, b, intensity=it)
        pop = search.breed(pop, fit, basis, size=pop_size, elitism=elitism,
                           intensity=intensity, fresh=fresh)
    save(len(hist), done=True)
    return {'best_tree': best_tree, 'best_val': best_val, 'history': hist,
            'generations_run': len(hist), 'episodes': episodes,
            'const_accept': accept}
