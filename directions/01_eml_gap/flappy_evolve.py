"""
flappy_evolve.py — flappy_bird_with_ai/eml_distiller.evolve_eml with a
per-generation checkpoint and the two GAME-phase interventions of direction 1.

Import AFTER the flappy directory is on sys.path and EML_FLAPPY_ENV is set
(run_flappy.py does both).

With every option off this is evolve_eml step for step: the same calls to
`random` and `np.random` in the same order, the same trees, the same history
(tests/test_flappy.py checks it against the original). What is added:

  checkpoint  ckpt_path: the whole loop state at the TOP of every generation
              (population, counters, best tree, best VAL result, history,
              intervention state, random.getstate() and np.random.get_state())
              is written atomically; if the file exists the run resumes from
              it, and a resumed run is bit-identical to one that never
              stopped. The fitness cache is not saved: it memoises a pure
              function of (tree, seeds), so a cold cache changes run time only.
  const_opt   {'m', 'steps', 'sigma'}: in every GAME generation, after the
              ranking, the top m trees get `steps` (1+1)-ES steps on all their
              constants, every candidate scored on this generation's TRAIN
              layouts; the population shrinks by m*steps so a generation still
              plays population x games episodes.
  mixed       {'lam', 'anneal'}: GAME fitness = (f - lo)/(hi - lo)
              + lam(g) * fidelity, g = GAME generation index (gen -
              phase_switch), lam annealed linearly to 0 by anneal x the number
              of GAME generations. fidelity = fid(tree) (share of oracle
              flap/no-flap decisions the tree repeats). The champion is still
              judged on VAL by pure game score.
Neither option touches the DATA-phase generations.
"""

from __future__ import annotations

import json
import math
import os
import random
import time

import numpy as np

import config
from config import DEPTH_PENALTIES
import eml_distiller as ED
from emlcore import search, pool_slice, FitnessCache
from emlcore.node import Node

from common import atomic_write_json, rng_dump, rng_load, lam_schedule, tune_top


def evolve_eml_ckpt(
    states: np.ndarray,
    targets: np.ndarray,
    mode: str = 'sigmoid',
    depth_penalty_name: str = 'medium',
    generations: int | None = None,
    population_size: int | None = None,
    elitism: int | None = None,
    patience: int | None = None,
    verbose: bool = True,
    should_stop=None,
    init_trees: list | None = None,
    data_fraction: float | None = None,
    *,
    ckpt_path: str | None = None,
    const_opt: dict | None = None,
    mixed: dict | None = None,
    fid=None,
    norm=None,
    spec_tag=None,
) -> dict:
    """evolve_eml(...) plus ckpt_path / const_opt / mixed (module docstring).
    Returns evolve_eml's dict plus 'episodes' (TRAIN games of the GAME phase),
    'const_accept' [accepted, tried] and 'resumed_at' (generation or None)."""
    if generations is None:     generations = config.EML_GENERATIONS
    if population_size is None: population_size = config.EML_POPULATION
    if elitism is None:         elitism = config.EML_ELITISM
    if patience is None:        patience = config.EML_PATIENCE

    const_opt = dict(const_opt or {})
    m_top = int(const_opt.get('m', 0))
    steps = int(const_opt.get('steps', 0))
    sigma0 = float(const_opt.get('sigma', 0.3))
    n_tune = m_top * steps
    pop_size = population_size - n_tune     # equal episodes per GAME generation
    if n_tune and pop_size <= elitism:
        raise ValueError('population too small for const_opt')
    if mixed and (fid is None or norm is None):
        raise ValueError('mixed fitness needs fid and norm')

    dp = DEPTH_PENALTIES[depth_penalty_name]
    basis = ED.make_basis()
    if data_fraction is None:
        data_fraction = 0.1
    phase_switch = (0 if data_fraction <= 0
                    else max(1, int(generations * data_fraction)))
    lam_at = lam_schedule(mixed, generations - phase_switch)

    max_frames = config.GA_MAX_FRAMES
    val_seeds = pool_slice(config.EML_SEED_POOL_VAL, config.EML_VAL_GAMES)
    subsample_size = min(5000, len(states))
    cache = FitnessCache()
    val_ctx = ('val', tuple(int(s) for s in val_seeds), max_frames)

    signature = {
        'generations': int(generations), 'population_size': int(population_size),
        'elitism': int(elitism), 'patience': int(patience), 'mode': mode,
        'depth_penalty': depth_penalty_name, 'data_fraction': float(data_fraction),
        'basis': basis.name, 'n_states': int(len(states)),
        'states_sum': float(np.asarray(states, dtype=np.float64).sum()),
        'max_frames': int(max_frames), 'val_seeds': [int(s) for s in val_seeds],
        'games': int(config.EML_INGAME_GAMES), 'const_opt': const_opt,
        'mixed': mixed, 'norm': list(norm) if norm else None, 'spec': spec_tag,
    }

    state = None
    if ckpt_path and os.path.exists(ckpt_path):
        with open(ckpt_path, encoding='utf-8') as f:
            state = json.load(f)
        if state.get('signature') != json.loads(json.dumps(signature)):
            raise RuntimeError(f'{ckpt_path} belongs to another run '
                               f'(signature differs); move it away to restart')

    def _tree(d):
        return Node.from_dict(d, basis) if d is not None else None

    if state is not None:
        population = [_tree(d) for d in state['population']]
        history = state['history']
        best_fitness_ever = state['best_fitness_ever']
        best_tree_ever = _tree(state['best_tree_ever'])
        patience_counter = state['patience_counter']
        stop_reason = state['stop_reason']
        best_val_fitness = state['best_val_fitness']
        best_val_result = state['best_val_result']
        episodes, accept, sig = state['episodes'], state['accept'], state['sig']
        gen0 = state['gen']
        elapsed0 = state['elapsed']
        rng_load(state['rng'])
        done = state['done']
        if verbose:
            print(f'    [ckpt] resuming at generation {gen0}'
                  + (' (finished)' if done else ''), flush=True)
    else:
        # Initialization. The DATA generations always use the full population
        # (so a const variant's DATA phase is the control's, bit for bit); the
        # GAME generations of a const variant use pop_size. With no DATA phase
        # (no-oracle) that starts at generation 0.
        init_n = pop_size if phase_switch == 0 else population_size
        population = [search.random_tree(basis, max_depth=3, force_op=True)
                      for _ in range(init_n)]
        if init_trees:
            n_warm = len(population) // 2
            warm = []
            for i, t in enumerate(init_trees):
                share = n_warm // len(init_trees) + (i < n_warm % len(init_trees))
                warm += search.seed_population(basis, share, seed_tree=t,
                                               intensity=0.5)
            population = warm[:n_warm] + population[:len(population) - n_warm]
        history = []
        best_fitness_ever = -1.0
        best_tree_ever = None
        patience_counter = 0
        stop_reason = ''
        best_val_fitness = -float('inf')
        best_val_result = None
        episodes, accept, sig = 0, [0, 0], {}
        gen0, elapsed0, done = 0, 0.0, False

    t0 = time.perf_counter()

    def save(gen, finished=False):
        if not ckpt_path:
            return
        atomic_write_json(ckpt_path, {
            'signature': signature, 'gen': gen, 'done': finished,
            'population': [t.to_dict() for t in population],
            'history': history, 'best_fitness_ever': best_fitness_ever,
            'best_tree_ever': (best_tree_ever.to_dict()
                               if best_tree_ever is not None else None),
            'patience_counter': patience_counter, 'stop_reason': stop_reason,
            'best_val_fitness': best_val_fitness,
            'best_val_result': best_val_result,
            'episodes': episodes, 'accept': accept, 'sig': sig,
            'elapsed': elapsed0 + time.perf_counter() - t0,
            'rng': rng_dump()})

    gen = gen0
    for gen in (range(gen0, generations) if not done else ()):
        save(gen)
        if should_stop is not None and should_stop():
            stop_reason = 'cancelled'
            if verbose:
                print(f"    -> Cancelled at gen {gen}.")
            break

        intensity = max(0.1, 1.0 - gen / (generations * 0.7))
        use_ingame = gen >= phase_switch

        if use_ingame and gen == phase_switch and phase_switch > 0:
            best_fitness_ever = -float('inf')
            patience_counter = 0
            if verbose:
                print(f"    -- Phase switch DATA -> GAME at gen {gen}, baseline reset.")

        lam = 0.0
        if use_ingame:
            n_games = config.EML_INGAME_GAMES
            gen_seeds = pool_slice(config.EML_SEED_POOL_TRAIN, n_games,
                                   offset=gen * n_games)
            game_ctx = ('game', tuple(int(s) for s in gen_seeds))

            def _game_fit(tree):
                if tree.n_unique_vars() == 0:
                    return 0.0
                f = ED._ingame_fitness(tree, gen_seeds)
                return max(0.0, f - dp * tree.depth() * 50.0)
            fitness_scores = cache.map(population, game_ctx, _game_fit)
            episodes += len(population) * n_games
            lam = lam_at(gen - phase_switch)
            if lam > 0:
                lo, hi = norm
                fitness_scores = [(f - lo) / (hi - lo) + lam * fid(t)
                                  for f, t in zip(fitness_scores, population)]
            if n_tune:
                def _score(cand, lam=lam, ctx=game_ctx, gf=_game_fit):
                    f = cache.get(cand, ctx, gf)
                    if lam > 0:
                        lo, hi = norm
                        return (f - lo) / (hi - lo) + lam * fid(cand)
                    return f
                population = list(population)
                fitness_scores = list(fitness_scores)
                n = tune_top(population, fitness_scores, m=m_top, steps=steps,
                             sigma0=sigma0, lim=basis.const_abs_max, sig=sig,
                             score=_score, accept=accept)
                episodes += n * n_games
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
                f = ED._compute_fitness(tree, fit_states, fit_targets, dp, mode)
                fitness_scores.append(f)

        ranked = sorted(zip(fitness_scores, population),
                        key=lambda x: x[0], reverse=True)
        fitness_scores = [f for f, _ in ranked]
        population = [t for _, t in ranked]

        best_fitness = fitness_scores[0]
        avg_fitness = sum(fitness_scores) / len(fitness_scores)
        best_tree = population[0]

        phase_str = "GAME" if use_ingame else "DATA"
        gen_stats = {
            'generation': gen,
            'best_fitness': best_fitness,
            'avg_fitness': avg_fitness,
            'best_depth': best_tree.depth(),
            'best_size': best_tree.size(),
            'best_formula': best_tree.to_string(),
            'intensity': intensity,
            'phase': phase_str,
        }
        if mixed and use_ingame:
            gen_stats['lam'] = lam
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
                  (f" | ~{score_est}p" if use_ingame else "") +
                  f" | {time.perf_counter() - t0 + elapsed0:.0f}s", flush=True)

        if patience > 0 and patience_counter >= patience:
            stop_reason = f'plateau_{patience}'
            if verbose:
                print(f"    -> Early stop: no improvement for {patience} gens.")
            break

        # The next generation: pop_size trees if it is a GAME generation
        # (pop_size = population_size unless const_opt is on).
        population = search.breed(
            population, fitness_scores, basis,
            size=pop_size if gen + 1 >= phase_switch else population_size,
            elitism=elitism,
            intensity=intensity,
            p_mutate=0.45, p_cross=0.75, p_cross_mutate=0.3, tournament_k=5)

    if not done:
        save(gen, finished=True)
    elapsed = elapsed0 + time.perf_counter() - t0

    if best_tree_ever is None:
        best_tree_ever = population[0]

    if best_val_result is None:
        best_val_result = ED.score_episodes(best_tree_ever, val_seeds, max_frames)

    return {
        'best_tree': best_tree_ever,
        'best_agent': ED.EMLAgent(best_tree_ever),
        'history': history,
        'elapsed': elapsed,
        'stopped_early': bool(stop_reason),
        'stop_reason': stop_reason,
        'val_result': best_val_result,
        'val_score': best_val_result['avg_score'],
        'episodes': episodes,
        'const_accept': accept,
        'resumed_at': gen0 if state is not None else None,
    }
