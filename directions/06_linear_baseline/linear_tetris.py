"""
Linear Tetris baseline: score(placement) = w . features(afterstate).

The classic recipe of the Tetris literature (Dellacherie-style evaluation,
weights by noisy cross-entropy, Szita & Lorincz 2006, or CMA-ES, Boumaza 2009),
run on THIS project's simulator, features and protocol so that it can be put in
the same table as report/CONTROLS.md:

  * the same 19 afterstate features the formulas see (tetris/features.py).
    The formulas also get a one-hot of the next piece (7 inputs); in a linear
    score that one-hot is the same for every candidate placement, so it cannot
    change the argmax and is left out (it would only add dead weights);
  * the same GAME-phase protocol as tetris/eml_distiller.evolve_ingame:
    population 60, 40 generations, 3 TRAIN games per evaluation (seeds rotated
    every generation, shared inside a generation), fitness = lines*100 +
    placements, the generation champion re-scored on 8 VAL games and the best
    by VAL returned. Budget = 60*40*3 = 7200 TRAIN games, which is the GAME
    phase's maximum (it may stop earlier on patience; this baseline never does);
  * TEST = the same 30 seeds (5000..5029), max_placements 100 000.

Atomic checkpoint after every generation (<out>/ckpt_<algo>_<seed>.pkl, written
to a temp file, fsynced, then os.replace), so a power cut loses at most one
generation; rerunning the same command resumes.

    EML_TETRIS_ENV=garbage python directions/06_linear_baseline/linear_tetris.py \
        --algo ce --seed 20 --out directions/06_linear_baseline/results
"""
import argparse
import json
import os
import pickle
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tetris'))

import numpy as np                                   # noqa: E402

import config                                        # noqa: E402
from env import TetrisEnv                            # noqa: E402
from emlcore import pool_slice                       # noqa: E402

N_W = 19
FEATURE_NAMES = ['h0', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'h7', 'h8', 'h9',
                 'holes', 'bumpiness', 'agg_h', 'max_h', 'wells', 'row_trans',
                 'col_trans', 'cleared', 'landing_h']


def dellacherie_weights() -> np.ndarray:
    """Dellacherie's hand-tuned weights mapped onto our normalised features.

    Raw: -landing_h -row_trans -col_trans -4 holes -wells +eroded. Our feature
    is f = 2 v / M - 1, so a raw weight a becomes a * M / 2. We have no
    'eroded cells'; lines cleared stands in for it (a proxy, not the same).
    """
    H = config.BOARD_H_TOTAL
    W = config.BOARD_W
    w = np.zeros(N_W)
    w[18] = -1.0 * H / 2                          # landing height
    w[15] = -1.0 * 2 * (W + 1) * H / 2            # row transitions
    w[16] = -1.0 * 2 * W * H / 2                  # column transitions
    w[10] = -4.0 * 40.0 / 2                       # holes
    w[14] = -1.0 * 40.0 / 2                       # wells
    w[17] = +1.0 * 4.0 / 2                        # cleared (proxy for eroded)
    return w / np.abs(w).max()


def play(w: np.ndarray, seeds, max_placements: int):
    """One game per seed with a fresh env (same as eml_distiller.play_episodes)."""
    lines, steps = [], []
    for s in seeds:
        env = TetrisEnv(seed=int(s), max_placements=0)
        obs = env.reset()
        f = 0
        while not env.done and f < max_placements:
            legal = np.flatnonzero(obs['mask'] > 0)
            if len(legal) == 0:
                break
            vals = obs['afeats'][legal, :N_W].astype(np.float64) @ w
            a = int(legal[int(np.argmax(vals))])
            obs, _, _, _ = env.step_placement(a)
            f += 1
        lines.append(int(env.score))
        steps.append(f)
    return lines, steps


def score(w, seeds, max_placements):
    lines, steps = play(w, seeds, max_placements)
    la, sa = np.asarray(lines, float), np.asarray(steps, float)
    return {'lines': lines, 'steps': steps,
            'avg_lines': float(la.mean()),
            'std_lines': float(la.std(ddof=1)) if len(la) > 1 else 0.0,
            'fitness': float(la.mean() * 100.0 + sa.mean()),
            'n_capped': int((sa >= max_placements).sum())}


# ── optimizers: ask() -> (pop, N_W), tell(pop, fitness) ──────────────────────

class NoisyCE:
    """Noisy cross-entropy (Szita & Lorincz 2006): elite 10 of 60, added noise
    decreasing linearly to 0 over the first half of the run."""

    def __init__(self, seed, popsize, generations, sigma0=1.0, noise0=0.25,
                 elite_frac=1 / 6):
        self.rng = np.random.default_rng(seed)
        self.mu = np.zeros(N_W)
        self.var = np.full(N_W, sigma0 ** 2)
        self.popsize = popsize
        self.n_elite = max(2, int(round(popsize * elite_frac)))
        self.noise0 = noise0
        self.generations = generations
        self.t = 0

    def ask(self):
        return self.mu + np.sqrt(self.var) * self.rng.standard_normal(
            (self.popsize, N_W))

    def tell(self, pop, fit):
        elite = pop[np.argsort(fit)[::-1][:self.n_elite]]
        noise = self.noise0 * max(0.0, 1.0 - self.t / (self.generations / 2))
        self.mu = elite.mean(axis=0)
        self.var = elite.var(axis=0) + noise
        self.t += 1


class CMA:
    """CMA-ES (pycma), popsize 60 to match the GAME phase; maximises fitness."""

    def __init__(self, seed, popsize, generations, sigma0=0.5):
        import cma
        self.es = cma.CMAEvolutionStrategy(
            np.zeros(N_W), sigma0,
            {'popsize': popsize, 'seed': int(seed) + 1, 'verbose': -9,
             'maxiter': generations + 1})

    def ask(self):
        return np.asarray(self.es.ask())

    def tell(self, pop, fit):
        self.es.tell(list(pop), [-float(f) for f in fit])


ALGOS = {'ce': NoisyCE, 'cma': CMA}


def atomic_pickle(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def run(algo, seed, out, generations, popsize, n_games, val_games, test_games,
        max_placements, verbose=True):
    os.makedirs(out, exist_ok=True)
    res_path = os.path.join(out, f'{algo}_seed_{seed}.json')
    if os.path.exists(res_path):
        print(f'{res_path} exists, skipping')
        return json.load(open(res_path))
    ckpt = os.path.join(out, f'ckpt_{algo}_{seed}.pkl')
    val_seeds = pool_slice(config.EML_SEED_POOL_VAL, val_games)

    if os.path.exists(ckpt):
        with open(ckpt, 'rb') as f:
            st = pickle.load(f)
        print(f'resume {algo} seed {seed} from gen {st["gen"]}')
    else:
        np.random.seed(seed)
        st = {'gen': 0, 'opt': ALGOS[algo](seed, popsize, generations),
              'history': [], 'val_history': [], 'best_val': None,
              'best_w': None, 'train_games': 0, 'val_games': 0,
              'elapsed': 0.0}

    while st['gen'] < generations:
        t0 = time.time()
        gen = st['gen']
        opt = st['opt']
        pop = opt.ask()
        gen_seeds = pool_slice(config.EML_SEED_POOL_TRAIN, n_games,
                               offset=gen * n_games)
        fit = np.array([score(w, gen_seeds, max_placements)['fitness']
                        for w in pop])
        st['train_games'] += len(pop) * n_games
        opt.tell(pop, fit)
        champ = pop[int(np.argmax(fit))].copy()
        v = score(champ, val_seeds, max_placements)
        st['val_games'] += val_games
        st['history'].append(float(fit.max()))
        st['val_history'].append(v['fitness'])
        if st['best_val'] is None or v['fitness'] > st['best_val']['fitness']:
            st['best_val'], st['best_w'] = v, champ
        st['gen'] = gen + 1
        st['elapsed'] += time.time() - t0
        atomic_pickle(st, ckpt)
        if verbose:
            print(f'[{algo} s{seed}] gen {gen:>2} train {fit.max()/100:7.1f} '
                  f'val {v["avg_lines"]:7.1f}  best val '
                  f'{st["best_val"]["avg_lines"]:7.1f}  {time.time()-t0:5.1f}s',
                  flush=True)

    test_seeds = pool_slice(config.EML_SEED_POOL_TEST, test_games)
    w = st['best_w']
    t = score(w, test_seeds, max_placements)
    out_d = {
        'task': 'tetris', 'profile': config.TETRIS_ENV, 'algo': algo,
        'opt_seed': seed, 'generations': generations, 'popsize': popsize,
        'games_per_eval': n_games, 'train_games': st['train_games'],
        'val_games_used': st['val_games'],
        'val_lines': st['best_val']['avg_lines'],
        'val_std': st['best_val']['std_lines'],
        'test_lines': t['avg_lines'], 'test_std': t['std_lines'],
        'test_per_game': t['lines'], 'test_steps': t['steps'],
        'test_seeds': [int(s) for s in test_seeds],
        'test_n_capped': t['n_capped'], 'max_placements': max_placements,
        'weights': dict(zip(FEATURE_NAMES, map(float, w))),
        'history': st['history'], 'val_history': st['val_history'],
        'fit_sec': st['elapsed'],
    }
    with open(res_path, 'w', encoding='utf-8') as f:
        json.dump(out_d, f, indent=2)
    print(f'{algo} seed {seed}: VAL {out_d["val_lines"]:.1f} TEST '
          f'{out_d["test_lines"]:.1f} ± {out_d["test_std"]:.1f} '
          f'({st["elapsed"]/60:.1f} min)')
    return out_d


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--algo', choices=sorted(ALGOS) + ['dellacherie'],
                   required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    p.add_argument('--generations', type=int, default=config.EML_JOINT_GENERATIONS)
    p.add_argument('--popsize', type=int, default=config.EML_JOINT_POPULATION)
    p.add_argument('--games', type=int, default=config.EML_INGAME_GAMES)
    p.add_argument('--val-games', type=int, default=config.EML_VAL_GAMES)
    p.add_argument('--test-games', type=int, default=config.EML_TEST_GAMES)
    p.add_argument('--max-placements', type=int,
                   default=config.EML_INGAME_MAX_PLACEMENTS)
    a = p.parse_args(argv)
    if a.algo == 'dellacherie':
        # No search: the hand-tuned reference, scored on TEST only.
        os.makedirs(a.out, exist_ok=True)
        w = dellacherie_weights()
        seeds = pool_slice(config.EML_SEED_POOL_TEST, a.test_games)
        t = score(w, seeds, a.max_placements)
        d = {'algo': 'dellacherie', 'profile': config.TETRIS_ENV,
             'test_lines': t['avg_lines'], 'test_std': t['std_lines'],
             'test_per_game': t['lines'], 'test_steps': t['steps'],
             'test_n_capped': t['n_capped'],
             'weights': dict(zip(FEATURE_NAMES, map(float, w)))}
        json.dump(d, open(os.path.join(a.out, 'dellacherie.json'), 'w'), indent=2)
        print(f'dellacherie TEST {t["avg_lines"]:.1f} ± {t["std_lines"]:.1f}')
        return
    run(a.algo, a.seed, a.out, a.generations, a.popsize, a.games, a.val_games,
        a.test_games, a.max_placements)


if __name__ == '__main__':
    main()
