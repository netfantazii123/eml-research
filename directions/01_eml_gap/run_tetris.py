"""
run_tetris.py — one (variant, GA seed) of direction 1 on Tetris, profile garbage.

    python directions/01_eml_gap/run_tetris.py --variant eml_const --seed 20

The pipeline is seed_study/tetris_seed.py (the controls study, see
report/CONTROLS.md): the same dataset (seed_study/data/tetris_garbage.npz),
the same DATA phase (distill(..., joint=True), base parameters, medium depth
penalty, random.seed(ga_seed)), the same GAME-phase budget, the same choice
between the GAME and DATA result, the same 30 TEST games. A variant changes
only what its spec in common.VARIANTS says; the GAME-phase interventions are
injected by tetris_game.GameHooks (eml_distiller itself is not edited).
Variants 'eml' / 'classic' / 'nooracle_*' are the controls themselves.

Budget: const variants play with a GAME population of 60 - m*steps, so a
generation plays the same number of TRAIN episodes as the 60-tree controls
(reported as train_episodes).

Writes results/tetris/<variant>/seed_<s>.json atomically at the end. Both
phases checkpoint under ckpt/tetris/<variant>/seed_<s>/ (GAME: every
generation; DATA: eml_distiller's default, every 10 generations), and
re-running the same command resumes automatically.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

os.environ['EML_TETRIS_ENV'] = 'garbage'   # before the task config is imported

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TASK = os.path.join(ROOT, 'tetris')
for p in (ROOT, TASK, HERE):
    if p in sys.path:
        sys.path.remove(p)
sys.path[:0] = [HERE, TASK, ROOT]

import numpy as np                                              # noqa: E402

import config                                                   # noqa: E402
import eml_distiller as ED                                      # noqa: E402
from emlcore import checkpoint                                  # noqa: E402

from common import VARIANTS, atomic_write_json, group_fidelity_fn  # noqa: E402
from tetris_game import GameHooks                               # noqa: E402

DATASET = os.path.join(ROOT, 'seed_study', 'data', 'tetris_garbage.npz')
ORACLE = os.path.join(TASK, 'models', 'garbage_ppo.pt')
NORM_PATH = os.path.join(HERE, 'data', 'norm_tetris_garbage.json')


def _apply_smoke():
    config.EML_GENERATIONS = 4
    config.EML_POPULATION = 40
    config.EML_JOINT_GENERATIONS = 3
    config.EML_JOINT_POPULATION = 40
    config.EML_INGAME_GAMES = 1
    config.EML_VAL_GAMES = 2
    config.EML_TEST_GAMES = 2
    config.EML_INGAME_MAX_PLACEMENTS = 60
    config.EML_PARETO_MAX_POINTS = 2


# ── normalisation of the mixed fitness ────────────────────────────────────────

def _policy_fitness(choose, seeds, max_placements):
    """GAME fitness (avg lines * 100 + avg placements) of any policy."""
    from env import TetrisEnv
    lines, steps = [], []
    for s in seeds:
        env = TetrisEnv(seed=int(s), max_placements=0)
        obs = env.reset()
        f = 0
        while not env.done and f < max_placements:
            a = choose(obs)
            if a < 0:
                break
            obs, _, _, _ = env.step_placement(a)
            f += 1
        lines.append(env.score)
        steps.append(f)
    return float(np.mean(lines) * 100.0 + np.mean(steps)), lines, steps


def compute_norm(path=NORM_PATH):
    """(lo, hi) = GAME fitness of a uniform random policy / of the PPO oracle
    on the VAL seeds the GAME phase selects on. Computed once (needs torch)
    and cached in data/; every run of every seed reads the same numbers."""
    val_seeds = ED.pool_slice(config.EML_SEED_POOL_VAL, config.EML_VAL_GAMES)
    maxp = config.EML_INGAME_MAX_PLACEMENTS
    tag = f'garbage|{list(val_seeds)}|{maxp}'
    cached = {}
    if os.path.exists(path):
        cached = json.load(open(path))
        if tag in cached:
            return tuple(cached[tag]['norm'])
    import torch
    from cnn_oracle import TetrisCNN, obs_to_tensors
    import storage
    torch.set_num_threads(1)
    dev = torch.device('cpu')
    net = TetrisCNN().to(dev)
    storage.load_oracle(net, ORACLE, device=dev)
    net.eval()

    def oracle_choose(obs):
        grid, scalars, afeats, mask = obs_to_tensors(obs, dev)
        with torch.no_grad():
            lg = net.get_logits(grid, scalars, afeats, mask)
        return int(torch.argmax(lg, dim=-1).item())

    rng = np.random.default_rng(777)

    def random_choose(obs):
        legal = np.flatnonzero(obs['mask'] > 0)
        return int(rng.choice(legal)) if len(legal) else -1

    lo, lo_l, lo_s = _policy_fitness(random_choose, val_seeds, maxp)
    hi, hi_l, hi_s = _policy_fitness(oracle_choose, val_seeds, maxp)
    if abs(hi - lo) < 1e-9:
        hi = lo + 1.0
    cached[tag] = {'norm': [lo, hi], 'random_lines': lo_l, 'random_steps': lo_s,
                   'oracle_lines': hi_l, 'oracle_steps': hi_s,
                   'oracle': os.path.relpath(ORACLE, ROOT),
                   'what': 'GAME fitness (lines*100 + placements) on VAL'}
    atomic_write_json(path, cached, indent=1)
    return lo, hi


# ── one run ───────────────────────────────────────────────────────────────────

def run(variant, seed, *, smoke=False, results_dir=None, ckpt_dir=None,
        verbose=True):
    spec = VARIANTS[variant]
    if smoke:
        _apply_smoke()
    results_dir = results_dir or os.path.join(
        HERE, 'results_smoke' if smoke else 'results', 'tetris')
    ckpt_dir = ckpt_dir or os.path.join(
        HERE, 'ckpt_smoke' if smoke else 'ckpt', 'tetris')
    out_path = os.path.join(results_dir, variant, f'seed_{seed}.json')
    if os.path.exists(out_path):
        print(f'{out_path} exists, skipping')
        return json.load(open(out_path))
    ckpt = os.path.join(ckpt_dir, variant, f'seed_{seed}')
    os.chdir(TASK)       # tetris_seed.py is run from tetris/

    const = spec.get('const')
    pop0 = config.EML_JOINT_POPULATION
    if const:
        config.EML_JOINT_POPULATION = pop0 - int(const['m']) * int(const['steps'])
        assert config.EML_JOINT_POPULATION > config.EML_JOINT_ELITISM

    params = {'generations': config.EML_GENERATIONS,
              'population': config.EML_POPULATION,
              'depth_penalty': 'medium',
              'max_depth': config.EML_MAX_DEPTH,
              'var_bonus': config.EML_VAR_BONUS,
              'game_generations': config.EML_JOINT_GENERATIONS,
              'game_population': config.EML_JOINT_POPULATION,
              'no_oracle': not spec['oracle']}

    fid = norm = None
    features = logits = groups = None
    if spec['oracle']:
        from dataset_collector import load_dataset, compute_sample_weights
        features, logits, groups = load_dataset(DATASET)
    if spec.get('mixed'):
        fid = group_fidelity_fn(features, logits, groups, max_groups=2000,
                                seed=seed)
        norm = compute_norm(NORM_PATH if not smoke else
                            os.path.join(ckpt_dir, 'norm_smoke.json'))

    hooks = GameHooks(spec, fid=fid, norm=norm,
                      generations=config.EML_JOINT_GENERATIONS).install()
    resuming = os.path.isdir(ckpt)
    random.seed(seed)
    t0 = time.time()
    try:
        if not spec['oracle']:
            gdir = os.path.join(ckpt, 'game')
            res_from = gdir if checkpoint.list_points(gdir) else None
            os.makedirs(ckpt, exist_ok=True)
            jres = ED.evolve_ingame(None, basis=ED.make_basis(spec['basis']),
                                    verbose=verbose, checkpoint_dir=gdir,
                                    resume=res_from)
            tree = jres['best_tree']
            result = {'trees': [tree],
                      'val_lines': jres['val_result']['avg_lines'],
                      'val_result': jres['val_result'],
                      'static': ED.static_metrics(tree),
                      'joint_result': jres, 'base_lines': None}
            game_kept = True
        else:
            weights = compute_sample_weights(logits, groups)
            os.makedirs(ckpt, exist_ok=True)
            result = ED.distill(features, logits, weights, groups=groups,
                                depth_penalty_name=params['depth_penalty'],
                                data_generations=params['generations'],
                                data_population=params['population'],
                                joint=True, basis_name=spec['basis'],
                                verbose=verbose, checkpoint_dir=ckpt,
                                resume=ckpt if resuming else None)
            tree = result['trees'][0]
            jres = result['joint_result']
            game_kept = tree is jres['best_tree']
    finally:
        hooks.uninstall()
    fit_sec = time.time() - t0

    seeds = ED.pool_slice(config.EML_SEED_POOL_TEST, config.EML_TEST_GAMES)
    test = ED.score_episodes(tree, seeds, config.EML_INGAME_MAX_PLACEMENTS)
    try:
        import runs as runs_mod
        prov = runs_mod.provenance()
    except Exception as e:                      # noqa: BLE001
        prov = {'error': repr(e)}
    st = hooks.state
    out = {
        'task': 'tetris', 'variant': variant, 'spec': spec, 'smoke': smoke,
        'ga_seed': seed, 'basis': spec['basis'],
        'profile': config.TETRIS_ENV,
        'params': params,
        'dataset': os.path.relpath(DATASET, ROOT) if spec['oracle'] else None,
        'val_lines': result['val_lines'],
        'val_std': result['val_result']['std_lines'],
        'test_lines': test['avg_lines'], 'test_std': test['std_lines'],
        'test_per_game': [int(x) for x in test['lines']],
        'test_seeds': [int(s) for s in seeds],
        'test_steps': [int(x) for x in test['steps']],
        'test_n_capped': test.get('n_capped'),
        'max_placements': config.EML_INGAME_MAX_PLACEMENTS,
        'size': tree.size(), 'depth': tree.depth(),
        'nvars': tree.n_unique_vars(), 'static': result['static'],
        'formula': tree.to_string(), 'tree': tree.to_dict(),
        'fit_sec': fit_sec, 'resumed': resuming,
        # GAME phase
        'game_tree_kept': bool(game_kept),
        'data_val_lines': result.get('base_lines'),
        'data_tree': (result['data_trees'][0].to_dict()
                      if result.get('data_trees') else None),
        'game_generations_run': len(jres['history']),
        'game_history': jres['history'], 'game_val_history': jres['val_history'],
        'game_val_lines': jres['val_result']['avg_lines'],
        'train_episodes': st['episodes'],
        'train_episodes_per_generation': (config.EML_JOINT_POPULATION
                                          + (const['m'] * const['steps']
                                             if const else 0))
                                         * config.EML_INGAME_GAMES,
        'const_accept': st['accept'], 'tune_evals': st['tune_evals'],
        'mixed_norm': list(norm) if norm else None,
        'fid_groups': getattr(fid, 'n_groups', None),
        'fidelity_final': fid(tree) if fid is not None else None,
        'code_root': ROOT, 'provenance': prov,
    }
    if fid is None and spec['oracle']:
        out['fidelity_final'] = group_fidelity_fn(
            features, logits, groups, max_groups=2000, seed=seed)(tree)
    atomic_write_json(out_path, out, indent=1)
    print(f'[tetris {variant} s{seed}] VAL {out["val_lines"]:.2f}  TEST '
          f'{out["test_lines"]:.2f} ± {out["test_std"]:.2f}  size {out["size"]}'
          f'  eps {out["train_episodes"]}  {fit_sec / 60:.1f} min', flush=True)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--variant', required=True, choices=sorted(VARIANTS))
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--smoke', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--prepare', action='store_true',
                   help='only compute the cached mixed-fitness normalisation')
    p.add_argument('--quiet', action='store_true')
    a = p.parse_args(argv)
    if a.prepare:
        print(compute_norm())
        return
    run(a.variant, a.seed, smoke=a.smoke, verbose=not a.quiet)


if __name__ == '__main__':
    main()
