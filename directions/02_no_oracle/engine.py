"""
engine.py — oracle-free policy search with a checkpoint after EVERY generation.

One loop for every searcher, with the seed discipline of the GAME phase:
  * generation g plays `games` TRAIN seeds at offset g*games, the same seeds
    for the whole population (common random numbers);
  * the generation champion is re-scored on the VAL seeds; the returned
    policy is the best BY VAL, and `patience` generations without a new VAL
    best stop the run;
  * TEST is played once, at the end, and never selected on.

Searchers
  sym     genetic programming over formula trees (EML or classical basis),
          the GAME phase of the controls study started from random trees,
          with each task's original breeding settings (adapters.py).
  cem     cross-entropy method over a parametric policy (linear or MLP) with
          decreasing extra noise; same population, generations, games, VAL.

Saves (power can drop at any moment): after every generation the whole state
(population / CEM distribution, Python and NumPy RNG states, counters, VAL
cache, cumulative env steps and wall time) is pickled to state.pkl.tmp,
fsync'ed and os.replace'd over state.pkl; the previous one is kept as
state.prev.pkl. A resumed run continues bit-for-bit as if never interrupted
(tests/test_resume.py kills a run and checks that).
"""
from __future__ import annotations

import math
import os
import pickle
import random
import time

import numpy as np

from policies import POLICIES


# ── state files ──────────────────────────────────────────────────────────────

def replace_retry(src, dst, tries=40):
    """os.replace that waits out a short-lived lock on dst: on Windows an
    antivirus scan or the search indexer can hold a just-written file open,
    and the rename fails with PermissionError. One failed save must not kill
    a run that has been going for hours."""
    for i in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(min(0.05 * 2 ** i, 2.0))


def save_state(ckpt_dir, state):
    os.makedirs(ckpt_dir, exist_ok=True)
    cur = os.path.join(ckpt_dir, 'state.pkl')
    tmp = cur + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    if os.path.exists(cur):
        replace_retry(cur, os.path.join(ckpt_dir, 'state.prev.pkl'))
    replace_retry(tmp, cur)
    try:                                   # make the rename itself durable
        fd = os.open(ckpt_dir, os.O_RDONLY)
        os.fsync(fd)
        os.close(fd)
    except OSError:
        pass


def load_state(ckpt_dir):
    for name in ('state.pkl', 'state.prev.pkl'):
        p = os.path.join(ckpt_dir, name)
        if os.path.exists(p):
            try:
                with open(p, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:          # truncated by a power cut
                print(f'[ckpt] {p} unreadable ({e!r}), trying the previous one')
    return None


# ── searchers ────────────────────────────────────────────────────────────────

class SymSearcher:
    kind = 'sym'

    def __init__(self, adapter, basis_name, spec):
        from emlcore import search
        self.search = search
        self.ad = adapter
        self.basis_name = basis_name
        self.basis = adapter.make_basis(basis_name)
        self.spec = spec
        self.pop = None

    def init(self):
        s = self.spec
        if s['init'] == 'random_force_op':
            self.pop = [self.search.random_tree(self.basis, max_depth=3, force_op=True)
                        for _ in range(s['population'])]
        else:
            self.pop = self.search.seed_population(self.basis, s['population'],
                                                   max_depth=3)

    def ask(self):
        return self.pop

    def fitness(self, pols, raw):
        return np.array([self.ad.sym_fitness(t, f) for t, f in zip(pols, raw)])

    def tell(self, pols, fit, gen):
        s = self.spec
        order = np.argsort(-fit, kind='stable')
        ranked = [pols[i] for i in order]
        fits = [float(fit[i]) for i in order]
        it = max(s['intensity_floor'],
                 1.0 - gen / (s['schedule'] * s['intensity_span']))
        self.pop = self.search.breed(ranked, fits, self.basis,
                                     size=s['population'], elitism=s['elitism'],
                                     intensity=it, **s['breed'])

    def dump(self, pol):
        return {'tree': pol.to_dict()}

    def load_pol(self, d):
        from emlcore import Node
        return Node.from_dict(d['tree'], self.basis)

    def get(self):
        return {'pop': [t.to_dict() for t in self.pop]}

    def set(self, d):
        from emlcore import Node
        self.pop = [Node.from_dict(x, self.basis) for x in d['pop']]

    def describe(self, pol):
        from emlcore import static_metrics
        m = static_metrics(pol)
        return {'formula': pol.to_string(), 'size': pol.size(),
                'depth': pol.depth(), 'nvars': pol.n_unique_vars(),
                'transcendental': m['n_transcendental'], 'static': m}


class CEMSearcher:
    kind = 'cem'

    def __init__(self, adapter, policy_name, spec):
        self.ad = adapter
        self.P = POLICIES[policy_name]
        self.F = adapter.F
        self.spec = spec
        self.n_elite = max(2, int(round(0.1 * spec['population'])))
        self.std0 = self.P.init_std(self.F)
        self.mean = self.var = None

    def init(self):
        self.mean = np.zeros(self.P.n_params(self.F))
        self.var = self.std0 ** 2

    def ask(self):
        n = self.spec['population']
        z = np.random.standard_normal((n - 1, len(self.mean)))
        thetas = np.vstack([self.mean, self.mean + z * np.sqrt(self.var)])
        return [self.P(t, self.F) for t in thetas]

    def fitness(self, pols, raw):
        return np.asarray(raw, dtype=np.float64)

    def tell(self, pols, fit, gen):
        s = self.spec
        order = np.argsort(-fit, kind='stable')[:self.n_elite]
        E = np.stack([pols[i].theta for i in order])
        self.mean = E.mean(0)
        extra = 0.1 * max(0.0, 1.0 - gen / (s['schedule'] * 0.8)) + 1e-3
        self.var = E.var(0) + extra * self.std0 ** 2

    def dump(self, pol):
        return {'theta': [float(x) for x in pol.theta]}

    def load_pol(self, d):
        return self.P(np.asarray(d['theta']), self.F)

    def get(self):
        return {'mean': self.mean.copy(), 'var': self.var.copy()}

    def set(self, d):
        self.mean, self.var = d['mean'].copy(), d['var'].copy()

    def describe(self, pol):
        return {'formula': pol.describe(), 'size': pol.size(),
                'n_params': len(pol.theta)}


def make_searcher(method, adapter, spec):
    if method == 'sym_eml':
        return SymSearcher(adapter, 'eml', spec)
    if method == 'sym_classic':
        return SymSearcher(adapter, 'classic', spec)
    if method == 'cem_linear':
        return CEMSearcher(adapter, 'linear', spec)
    if method == 'cem_mlp':
        return CEMSearcher(adapter, 'mlp', spec)
    raise ValueError(method)


METHODS = ('sym_eml', 'sym_classic', 'cem_linear', 'cem_mlp')


# ── the loop ─────────────────────────────────────────────────────────────────

def pool_slice(pool, n, offset=0):
    return [pool[(offset + i) % len(pool)] for i in range(n)]


def run_search(adapter, method, seed, *, ckpt_dir, pop_mult=1, gen_mult=1,
               games_mult=1, verbose=True, stop_after_gen=None):
    """Returns (best policy, searcher, info). stop_after_gen: test hook that
    exits the process right after that generation's checkpoint."""
    spec = dict(adapter.spec)
    spec['population'] = int(spec['population'] * pop_mult)
    spec['elitism'] = int(spec['elitism'] * pop_mult)
    spec['schedule'] = spec['generations'] = int(spec['generations'] * gen_mult)
    spec['patience'] = int(spec['patience'] * gen_mult)
    spec['games'] = int(round(spec['games'] * games_mult))
    S = make_searcher(method, adapter, spec)

    st = load_state(ckpt_dir)
    if st is not None:
        assert st['method'] == method and st['seed'] == seed, 'foreign checkpoint'
        assert st['spec'] == {k: v for k, v in spec.items()}, 'spec changed'
        random.setstate(st['py_rng'])
        np.random.set_state(st['np_rng'])
        S.set(st['searcher'])
        c = st['counters']
        adapter.steps = c['steps']
        if verbose:
            print(f'[resume] {method} s{seed} from gen {c["gen"]}', flush=True)
    else:
        random.seed(seed)
        np.random.seed(seed)
        S.init()
        c = {'gen': 0, 'best_val': -math.inf, 'best': None, 'stale': 0,
             'history': [], 'best_history': [], 'val_cache': {},
             'steps': 0, 'wall': 0.0, 'done': False, 'stop_reason': ''}

    best_pol = S.load_pol(c['best']) if c['best'] is not None else None
    G = spec['generations']
    while not c['done'] and c['gen'] < G:
        t0 = time.time()
        gen = c['gen']
        pols = S.ask()
        seeds = pool_slice(adapter.train_pool, spec['games'], gen * spec['games'])
        # duplicates inside a generation are played once (the result is exact)
        keys = [p.key() for p in pols]
        uniq = {}
        for i, k in enumerate(keys):
            uniq.setdefault(k, i)
        idx = list(uniq.values())
        raw_u = adapter.train_fitness([pols[i] for i in idx], seeds)
        raw_map = dict(zip(uniq.keys(), raw_u))
        raw = np.array([raw_map[k] for k in keys], dtype=np.float64)
        raw = np.where(np.isfinite(raw), raw, -np.inf)
        fit = S.fitness(pols, raw)
        fit = np.where(np.isfinite(fit), fit, -np.inf)
        champ = int(np.argmax(fit))
        ck = keys[champ]
        if ck not in c['val_cache']:
            c['val_cache'][ck] = adapter.val(pols[champ])
        v, vextra = c['val_cache'][ck]
        improved = v > c['best_val']
        if improved:
            best_pol = pols[champ]
            c['best_val'], c['best'], c['stale'] = v, S.dump(best_pol), 0
            c['best_history'].append({'gen': gen, 'steps': adapter.steps,
                                      'val': v, **vextra, 'policy': c['best']})
        else:
            c['stale'] += 1
        c['wall'] += time.time() - t0
        c['history'].append({'gen': gen, 'train_best': float(fit[champ]),
                             'train_median': float(np.median(fit[np.isfinite(fit)]))
                             if np.isfinite(fit).any() else None,
                             'val': v, 'steps': adapter.steps,
                             'wall': round(c['wall'], 2)})
        if verbose:
            print(f'  [{adapter.name} {method} s{seed}] gen {gen:4d} '
                  f'train {fit[champ]:10.1f} val {v:10.2f} best {c["best_val"]:10.2f} '
                  f'steps {adapter.steps:.3g} {c["wall"]:.0f}s', flush=True)
        c['gen'] = gen + 1
        if spec['patience'] > 0 and c['stale'] >= spec['patience']:
            c['done'], c['stop_reason'] = True, f'plateau_{spec["patience"]}'
        elif c['gen'] >= G:
            c['done'], c['stop_reason'] = True, 'generations'
        else:
            S.tell(pols, fit, gen)
        c['steps'] = adapter.steps
        save_state(ckpt_dir, {'method': method, 'seed': seed, 'spec': spec,
                              'py_rng': random.getstate(),
                              'np_rng': np.random.get_state(),
                              'searcher': S.get(), 'counters': c})
        if stop_after_gen is not None and gen >= stop_after_gen:
            os._exit(3)
    return best_pol, S, {'spec': spec, 'counters': c}
