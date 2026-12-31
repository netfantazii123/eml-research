"""
flappy_ckpt.py — flappy_bird_with_ai.eml_distiller.evolve_eml with checkpoints.

The Flappy GA had no save/resume: a 30-75 minute run lost to a power cut or a
container restart started again from generation 0. This is the same loop, line
for line (tests/test_flappy_ckpt.py checks that it returns the same tree as the
original, and that a run killed and resumed returns the same tree as one that
was never stopped), plus a state file written atomically every `every`
generations at the TOP of a generation:

    population, history, every counter of the loop, the python `random` state
    and the global numpy state (the DATA phase draws subsamples with
    np.random.choice).

The fitness cache is not saved: it only memoises deterministic game scores, so
a resumed run recomputes a few of them and otherwise replays exactly.

It lives here rather than in the task code so that the other directions keep
running the unchanged original.
"""

from __future__ import annotations

import json
import os
import random
import time

import numpy as np

from emlcore import search, pool_slice, FitnessCache
from emlcore.checkpoint import (atomic_write_json, python_rng_state,
                                set_python_rng_state)

import config                                    # flappy task config
from config import DEPTH_PENALTIES
import eml_distiller as ED

STATE_FILE = 'state.json'
FORMAT = 1


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def _np_state():
    s = np.random.get_state()
    return [s[0], s[1].tolist(), int(s[2]), int(s[3]), float(s[4])]


def _set_np_state(s):
    np.random.set_state((s[0], np.array(s[1], dtype=np.uint32), s[2], s[3], s[4]))


def evolve_eml_ckpt(states, targets, mode='sigmoid', depth_penalty_name='medium',
                    generations=None, population_size=None, elitism=None,
                    patience=None, verbose=True, data_fraction=None,
                    checkpoint_dir=None, every=5, signature=None,
                    _stop_after=None, make_basis=None):
    """
    evolve_eml (no init_trees / should_stop) + checkpoint_dir.

    If checkpoint_dir holds a state file, the run resumes from it (the
    signature must match). _stop_after=N raises SystemExit at the top of
    generation N, after saving: the tests use it to simulate a kill.
    """
    if generations is None:     generations = config.EML_GENERATIONS
    if population_size is None: population_size = config.EML_POPULATION
    if elitism is None:         elitism = config.EML_ELITISM
    if patience is None:        patience = config.EML_PATIENCE
    make_basis = make_basis or ED.make_basis

    dp = DEPTH_PENALTIES[depth_penalty_name]
    basis = make_basis()
    if data_fraction is None:
        data_fraction = 0.1
    phase_switch = (0 if data_fraction <= 0
                    else max(1, int(generations * data_fraction)))

    sig = dict(signature or {}, basis=basis.name, generations=generations,
               population=population_size, elitism=elitism, patience=patience,
               penalty=depth_penalty_name, data_fraction=data_fraction,
               mode=mode, n_states=int(len(states)),
               states_sum=float(np.asarray(states, dtype=np.float64).sum()),
               targets_sum=float(np.asarray(targets, dtype=np.float64).sum()))
    sig = json.loads(json.dumps(sig))
    state_path = os.path.join(checkpoint_dir, STATE_FILE) if checkpoint_dir else None

    max_frames = config.GA_MAX_FRAMES
    val_seeds = pool_slice(config.EML_SEED_POOL_VAL, config.EML_VAL_GAMES)
    subsample_size = min(5000, len(states))
    cache = FitnessCache()
    val_ctx = ('val', tuple(int(s) for s in val_seeds), max_frames)

    start_gen = 0
    elapsed_before = 0.0
    if state_path and os.path.exists(state_path):
        with open(state_path, encoding='utf-8') as f:
            st = json.load(f)
        if st.get('format') != FORMAT or st.get('signature') != sig:
            raise RuntimeError(f'{state_path} belongs to another run: '
                               f'{st.get("signature")} != {sig}')
        population = [ED.Node.from_dict(d, basis) for d in st['population']]
        history = st['history']
        best_fitness_ever = st['best_fitness_ever']
        best_tree_ever = (ED.Node.from_dict(st['best_tree_ever'], basis)
                          if st['best_tree_ever'] is not None else None)
        patience_counter = st['patience_counter']
        best_val_fitness = st['best_val_fitness']
        best_val_result = st['best_val_result']
        start_gen = st['generation']
        elapsed_before = st['elapsed']
        set_python_rng_state(st['py_rng'])
        _set_np_state(st['np_rng'])
        if verbose:
            print(f'    [ckpt] resuming at generation {start_gen} from {state_path}',
                  flush=True)
    else:
        population = [search.random_tree(basis, max_depth=3, force_op=True)
                      for _ in range(population_size)]
        history = []
        best_fitness_ever = -1.0
        best_tree_ever = None
        patience_counter = 0
        best_val_fitness = -float('inf')
        best_val_result = None
    stop_reason = ''

    t0 = time.perf_counter()

    def save(gen):
        if not state_path:
            return
        atomic_write_json(state_path, _jsonable({
            'format': FORMAT, 'signature': sig, 'generation': gen,
            'saved_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'elapsed': elapsed_before + time.perf_counter() - t0,
            'population': [t.to_dict() for t in population],
            'history': history,
            'best_fitness_ever': best_fitness_ever,
            'best_tree_ever': (best_tree_ever.to_dict()
                               if best_tree_ever is not None else None),
            'patience_counter': patience_counter,
            'best_val_fitness': (best_val_fitness
                                 if np.isfinite(best_val_fitness) else -1e300),
            'best_val_result': best_val_result,
            'py_rng': python_rng_state(), 'np_rng': _np_state(),
        }))

    for gen in range(start_gen, generations):
        if gen > start_gen and (gen - start_gen) % every == 0:
            save(gen)
        if _stop_after is not None and gen == _stop_after:
            save(gen)
            raise SystemExit(f'simulated kill at generation {gen}')

        intensity = max(0.1, 1.0 - gen / (generations * 0.7))
        use_ingame = gen >= phase_switch

        if use_ingame and gen == phase_switch and phase_switch > 0:
            best_fitness_ever = -float('inf')
            patience_counter = 0
            if verbose:
                print(f"    -- Phase switch DATA -> GAME at gen {gen}, baseline reset.")

        if use_ingame:
            n_games = config.EML_INGAME_GAMES
            gen_seeds = pool_slice(config.EML_SEED_POOL_TRAIN, n_games,
                                   offset=gen * n_games)

            def _game_fit(tree):
                if tree.n_unique_vars() == 0:
                    return 0.0
                f = ED._ingame_fitness(tree, gen_seeds)
                return max(0.0, f - dp * tree.depth() * 50.0)
            fitness_scores = cache.map(
                population, ('game', tuple(int(s) for s in gen_seeds)),
                _game_fit)
        else:
            if len(states) > subsample_size:
                idx = np.random.choice(len(states), subsample_size, replace=False)
                fit_states = states[idx]
                fit_targets = targets[idx]
            else:
                fit_states = states
                fit_targets = targets
            fitness_scores = []
            for tree in population:
                fitness_scores.append(
                    ED._compute_fitness(tree, fit_states, fit_targets, dp, mode))

        ranked = sorted(zip(fitness_scores, population),
                        key=lambda x: x[0], reverse=True)
        fitness_scores = [f for f, _ in ranked]
        population = [t for _, t in ranked]

        best_fitness = fitness_scores[0]
        avg_fitness = sum(fitness_scores) / len(fitness_scores)
        best_tree = population[0]

        phase_str = "GAME" if use_ingame else "DATA"
        gen_stats = {
            'generation': gen, 'best_fitness': best_fitness,
            'avg_fitness': avg_fitness, 'best_depth': best_tree.depth(),
            'best_size': best_tree.size(),
            'best_formula': best_tree.to_string(),
            'intensity': intensity, 'phase': phase_str,
        }
        history.append(gen_stats)

        if use_ingame:
            val_res = cache.get(best_tree, val_ctx, lambda t: ED.score_episodes(
                t, val_seeds, max_frames))
            gen_stats['val_score'] = val_res['avg_score']
            gen_stats['val_fitness'] = val_res['fitness']
            improved = val_res['fitness'] > best_val_fitness
            if improved:
                best_val_fitness = val_res['fitness']
                best_val_result = val_res
        else:
            improved = best_fitness > best_fitness_ever

        if improved:
            best_fitness_ever = max(best_fitness_ever, best_fitness)
            best_tree_ever = best_tree.clone()
            patience_counter = 0
        else:
            if use_ingame:
                patience_counter += 1

        if verbose and (gen % 10 == 0 or gen == generations - 1
                        or patience_counter >= patience):
            score_est = int(best_fitness // 100) if use_ingame else -1
            print(f"    Gen {gen:3d} [{phase_str}] | "
                  f"Fit: {best_fitness:10.1f} | "
                  f"D: {best_tree.depth()} S: {best_tree.size()} "
                  f"V: {best_tree.n_unique_vars()} | "
                  f"I: {intensity:.2f}" +
                  (f" | ~{score_est}p" if use_ingame else ""), flush=True)

        if patience > 0 and patience_counter >= patience:
            stop_reason = f'plateau_{patience}'
            if verbose:
                print(f"    -> Early stop: no improvement for {patience} gens.")
            break

        population = search.breed(
            population, fitness_scores, basis,
            size=population_size, elitism=elitism, intensity=intensity,
            p_mutate=0.45, p_cross=0.75, p_cross_mutate=0.3, tournament_k=5)

    elapsed = elapsed_before + time.perf_counter() - t0
    if best_tree_ever is None:
        best_tree_ever = population[0]
    if best_val_result is None:
        best_val_result = ED.score_episodes(best_tree_ever, val_seeds, max_frames)

    return {
        'best_tree': best_tree_ever,
        'history': history,
        'elapsed': elapsed,
        'stopped_early': bool(stop_reason),
        'stop_reason': stop_reason,
        'val_result': best_val_result,
        'val_score': best_val_result['avg_score'],
        'resumed_from_gen': start_gen,
    }
