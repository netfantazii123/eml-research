"""
run_flappy.py — one (variant, GA seed) of direction 1 on Flappy, profile ramp.

    python directions/01_eml_gap/run_flappy.py --variant eml_const --seed 0

The pipeline is seed_study/flappy_seed.py (the controls study, see
report/CONTROLS.md): oracle models/ramp_ga.pt, the dataset collected once from
it (collect_dataset(load_ga_model(oracle), mode='sigmoid'), as get_dataset in
flappy_seed.py), random.seed / np.random.seed(ga_seed), the same evolve_eml
budget (population 500, 500 generations, the first 10 % on the dataset),
the same 30 TEST layouts. The GA loop is flappy_evolve.evolve_eml_ckpt, a
copy of evolve_eml that checkpoints every generation and carries the GAME-
phase options; with options off it is evolve_eml bit for bit (tests).

Writes results/flappy/<variant>/seed_<s>.json atomically at the end; the loop
checkpoints to ckpt/flappy/<variant>/seed_<s>.json every generation, and
re-running the same command resumes automatically.

    python directions/01_eml_gap/run_flappy.py --prepare   # dataset + norm only
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import sys
import time

os.environ['EML_FLAPPY_ENV'] = 'ramp'      # before the task config is imported

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TASK = os.path.join(ROOT, 'flappy_bird_with_ai')
for p in (ROOT, TASK, HERE):
    if p in sys.path:
        sys.path.remove(p)
sys.path[:0] = [HERE, TASK, ROOT]

import numpy as np                                              # noqa: E402

import config                                                   # noqa: E402
import eml_distiller as ED                                      # noqa: E402

from common import VARIANTS, atomic_write_json, binary_fidelity_fn  # noqa: E402
from flappy_evolve import evolve_eml_ckpt                       # noqa: E402

ORACLE = os.path.join(TASK, 'models', 'ramp_ga.pt')
DATASET = os.path.join(HERE, 'data', 'flappy_ramp_dataset.npz')
NORM_PATH = os.path.join(HERE, 'data', 'norm_flappy_ramp.json')


def _file_sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def _apply_smoke():
    config.EML_POPULATION = 40
    config.EML_GENERATIONS = 20
    config.EML_PATIENCE = 5
    config.EML_INGAME_GAMES = 1
    config.EML_VAL_GAMES = 2
    config.EML_TEST_GAMES = 2
    config.GA_MAX_FRAMES = 1500
    config.EML_TEST_MAX_FRAMES = 1500


# ── dataset ───────────────────────────────────────────────────────────────────

def get_dataset(path=DATASET, oracle_path=ORACLE, verbose=True):
    """(states, targets) exactly as flappy_seed.get_dataset builds them.

    Reuses a dataset that flappy_seed.py cached for the same oracle under
    seed_study/ (its default is <out>/dataset.npz) if there is one; otherwise
    collects it (needs torch; deterministic: per-episode seeded envs and a
    deterministic oracle) and caches it at `path`."""
    sha = _file_sha(oracle_path)
    cands = [path] + sorted(glob.glob(os.path.join(ROOT, 'seed_study', '**',
                                                   '*.npz'), recursive=True))
    for c in cands:
        if not os.path.exists(c):
            continue
        try:
            d = np.load(c)
        except (OSError, ValueError):
            continue
        if {'states', 'targets', 'oracle_sha'} <= set(d.files) and \
                str(d['oracle_sha']) == sha:
            if verbose:
                print(f'dataset: {os.path.relpath(c, ROOT)}', flush=True)
            return d['states'], d['targets']
    import torch
    from storage import load_ga_model
    torch.set_num_threads(1)
    if verbose:
        print(f'collecting the dataset from {os.path.relpath(oracle_path, ROOT)} '
              f'({config.EML_DATASET_EPISODES} episodes)...', flush=True)
    t0 = time.time()
    states, targets = ED.collect_dataset(load_ga_model(oracle_path),
                                         mode='sigmoid')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f'.tmp{os.getpid()}.npz'
    np.savez_compressed(tmp, states=states, targets=targets,
                        oracle_sha=np.array(sha))
    os.replace(tmp, path)
    if verbose:
        print(f'  {len(states)} samples, {time.time() - t0:.0f}s -> {path}',
              flush=True)
    return states, targets


def compute_norm(path=NORM_PATH, oracle_path=ORACLE):
    """(lo, hi) = GAME fitness (score*100 + frames, no depth penalty) of a
    random policy (flap with p = 0.5, rng 777) / of the oracle on the VAL
    layouts. Computed once (needs torch), cached in data/."""
    val_seeds = ED.pool_slice(config.EML_SEED_POOL_VAL, config.EML_VAL_GAMES)
    maxf = config.GA_MAX_FRAMES
    tag = f'{config.FLAPPY_ENV}|{list(val_seeds)}|{maxf}|{_file_sha(oracle_path)}'
    cached = {}
    if os.path.exists(path):
        cached = json.load(open(path))
        if tag in cached:
            return tuple(cached[tag]['norm'])
    import torch
    from storage import load_ga_model
    from env import FlappyEnv
    torch.set_num_threads(1)
    net = load_ga_model(oracle_path)
    rng = np.random.default_rng(777)

    def play(act):
        sc, fr = [], []
        for s in val_seeds:
            env = FlappyEnv(seed=int(s))
            state = env.reset()
            f = 0
            while not env.done and f < maxf:
                state, _, _ = env.step(act(state))
                f += 1
            sc.append(int(env.score))
            fr.append(f)
        return float(np.mean(sc) * 100.0 + np.mean(fr)), sc, fr

    lo, lo_s, lo_f = play(lambda s: int(rng.random() < 0.5))
    hi, hi_s, hi_f = play(net.get_action)
    if abs(hi - lo) < 1e-9:
        hi = lo + 1.0
    cached[tag] = {'norm': [lo, hi], 'random_scores': lo_s, 'random_frames': lo_f,
                   'oracle_scores': hi_s, 'oracle_frames': hi_f,
                   'oracle': os.path.relpath(oracle_path, ROOT),
                   'what': 'GAME fitness (pipes*100 + frames) on VAL'}
    atomic_write_json(path, cached, indent=1)
    return lo, hi


# ── one run ───────────────────────────────────────────────────────────────────

def run(variant, seed, *, smoke=False, results_dir=None, ckpt_dir=None,
        verbose=True):
    spec = VARIANTS[variant]
    if smoke:
        _apply_smoke()
    config.EML_BASIS = spec['basis']
    results_dir = results_dir or os.path.join(
        HERE, 'results_smoke' if smoke else 'results', 'flappy')
    ckpt_dir = ckpt_dir or os.path.join(
        HERE, 'ckpt_smoke' if smoke else 'ckpt', 'flappy')
    out_path = os.path.join(results_dir, variant, f'seed_{seed}.json')
    if os.path.exists(out_path):
        print(f'{out_path} exists, skipping')
        return json.load(open(out_path))
    ck = os.path.join(ckpt_dir, variant, f'seed_{seed}.json')
    os.chdir(TASK)       # flappy_seed.py chdirs here too

    states, targets = get_dataset(verbose=verbose)
    fid = norm = None
    if spec.get('mixed'):
        fid = binary_fidelity_fn(states, targets, max_rows=2000, seed=seed)
        norm = compute_norm(NORM_PATH if not smoke else
                            os.path.join(ckpt_dir, 'norm_smoke.json'))

    random.seed(seed)
    np.random.seed(seed)
    resuming = os.path.exists(ck)
    t0 = time.time()
    res = evolve_eml_ckpt(states.astype(np.float32), targets, mode='sigmoid',
                          depth_penalty_name='medium', verbose=verbose,
                          data_fraction=None if spec['oracle'] else 0.0,
                          ckpt_path=ck, const_opt=spec.get('const'),
                          mixed=spec.get('mixed'), fid=fid, norm=norm,
                          spec_tag=variant)
    fit_sec = time.time() - t0
    tree = res['best_tree']
    from benchmark import test_agent_score
    seeds = ED.pool_slice(config.EML_SEED_POOL_TEST, config.EML_TEST_GAMES)
    scores = test_agent_score(ED.EMLAgent(tree), seeds=seeds)
    val = res.get('val_result') or {}
    const = spec.get('const')
    if fid is None and spec['oracle']:
        fid_final = binary_fidelity_fn(states, targets, max_rows=2000,
                                       seed=seed)(tree)
    else:
        fid_final = fid(tree) if fid is not None else None
    out = {
        'task': 'flappy', 'variant': variant, 'spec': spec, 'smoke': smoke,
        'ga_seed': seed, 'penalty': 'medium',
        'profile': config.FLAPPY_ENV, 'basis': spec['basis'],
        'no_oracle': not spec['oracle'],
        'max_frames': {'train_val': config.GA_MAX_FRAMES,
                       'test': config.EML_TEST_MAX_FRAMES},
        'val_games': config.EML_VAL_GAMES,
        'oracle': os.path.relpath(ORACLE, ROOT),
        'budget': {'population': config.EML_POPULATION,
                   'game_population': config.EML_POPULATION
                   - (const['m'] * const['steps'] if const else 0),
                   'generations': config.EML_GENERATIONS,
                   'patience': config.EML_PATIENCE,
                   'dataset_episodes': config.EML_DATASET_EPISODES},
        'dataset_size': int(len(states)),
        'val_score': val.get('avg_score'), 'val_scores': val.get('scores'),
        'test_score': float(np.mean(scores)),
        'test_std': float(np.std(scores, ddof=1)),
        'test_per_game': [int(s) for s in scores],
        'test_seeds': [int(s) for s in seeds],
        'size': tree.size(), 'depth': tree.depth(),
        'nvars': tree.n_unique_vars(), 'formula': tree.to_string(),
        'tree': tree.to_dict(), 'stop_reason': res.get('stop_reason'),
        'generations_run': len(res.get('history') or []),
        'fit_sec': fit_sec, 'elapsed_total': res['elapsed'],
        'resumed': resuming, 'code_root': ROOT,
        'train_episodes': res['episodes'],
        'const_accept': res['const_accept'],
        'mixed_norm': list(norm) if norm else None,
        'fidelity_final': fid_final,
        'history': [{k: h.get(k) for k in ('generation', 'phase', 'best_fitness',
                                           'val_score', 'val_fitness', 'lam',
                                           'best_size')}
                    for h in res['history']],
    }
    atomic_write_json(out_path, out, indent=1)
    print(f'[flappy {variant} s{seed}] VAL {out["val_score"]}  TEST '
          f'{out["test_score"]:.1f} ± {out["test_std"]:.1f}  size {out["size"]}'
          f'  eps {out["train_episodes"]}  {res["elapsed"] / 60:.1f} min',
          flush=True)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--variant', choices=sorted(VARIANTS))
    p.add_argument('--seed', type=int)
    p.add_argument('--smoke', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--prepare', action='store_true',
                   help='only collect the dataset and the mixed-fitness norm')
    p.add_argument('--quiet', action='store_true')
    a = p.parse_args(argv)
    if a.prepare:
        os.chdir(TASK)
        s, _ = get_dataset()
        print(len(s), compute_norm())
        return
    if a.variant is None or a.seed is None:
        p.error('--variant and --seed are required')
    run(a.variant, a.seed, smoke=a.smoke, verbose=not a.quiet)


if __name__ == '__main__':
    main()
