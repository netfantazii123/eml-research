"""
adapters.py — one interface over the six tasks, with the seed discipline and
GAME-phase settings of the code the controls study used (report/CONTROLS.md).

Task names:
    dock swingup highway forager      medium_tasks (vectorised)
    tetris_garbage                    tetris, EML_TETRIS_ENV=garbage
    flappy_ramp                       flappy_bird_with_ai, EML_FLAPPY_ENV=ramp

Tetris and Flappy both ship modules called `config`, `env`, `eml_distiller`,
so one process serves one task (the runner is one process per job anyway).

Every adapter counts environment steps actually simulated for live episodes
(placements in Tetris, frames in Flappy, decisions in the medium tasks), so
the cost of a search can be set against the oracle's training cost.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

MEDIUM = ('dock', 'swingup', 'highway', 'forager')
TASKS = MEDIUM + ('tetris_garbage', 'flappy_ramp')


class _CountingTask:
    """Proxy over a medium task: counts steps of episodes still alive."""

    def __init__(self, task):
        self._t = task
        self.steps = 0
        self._live = None

    def __getattr__(self, k):
        return getattr(self._t, k)

    def reset(self, seeds):
        self._live = np.ones(len(seeds), dtype=bool)
        return self._t.reset(seeds)

    def candidates(self, st):
        return self._t.candidates(st)

    def step(self, st, actions):
        self.steps += int(self._live.sum())
        r, done = self._t.step(st, actions)
        self._live &= ~np.asarray(done, dtype=bool)
        return r, done


class MediumAdapter:
    def __init__(self, name):
        from medium_tasks import pools
        from medium_tasks.tasks import TASKS as MT, play
        self.name = name
        self.pools = pools
        self._play = play
        self.task = _CountingTask(MT[name]())
        self.F = len(self.task.feature_names)
        self.feature_names = tuple(self.task.feature_names)
        # medium_tasks/game.py: game_phase defaults
        self.spec = dict(population=60, generations=40, elitism=6, games=4,
                         val_games=16, patience=15, max_depth=6,
                         intensity_floor=0.15, intensity_span=0.8,
                         breed=dict(p_mutate=0.45, p_cross=0.75,
                                    p_cross_mutate=0.3, tournament_k=5),
                         init='seed_population')
        self.train_pool = pools.TRAIN
        self.val_seeds = pools.VAL[:self.spec['val_games']]
        self.test_seeds = pools.TEST
        self._norm = None

    @property
    def steps(self):
        return self.task.steps

    @steps.setter
    def steps(self, v):
        self.task.steps = v

    def make_basis(self, basis_name):
        from emlcore import make_basis
        return make_basis(basis_name, self.F, self.feature_names,
                          max_depth=self.spec['max_depth'])

    def sym_fitness(self, tree, f):
        return f

    def train_fitness(self, pols, seeds):
        P, n = len(pols), len(seeds)
        all_seeds = [s for _ in range(P) for s in seeds]

        def score(flat):
            X = flat.reshape(P, -1, flat.shape[-1])
            out = np.empty(X.shape[:2])
            with np.errstate(all='ignore'):
                for i, t in enumerate(pols):
                    out[i] = t.evaluate_batch(X[i])
            return out.reshape(-1)
        ret = self._play(self.task, score, all_seeds, batch=len(all_seeds))
        return ret.reshape(P, n).mean(1)

    def _episodes(self, pol, seeds):
        def f(X):
            with np.errstate(all='ignore'):
                return pol.evaluate_batch(X)
        return self._play(self.task, f, seeds)

    def val(self, pol):
        r = self._episodes(pol, self.val_seeds)
        return float(r.mean()), {'val_metric': float(r.mean())}

    def norm(self):
        """Oracle / random TEST metric, read from the controls study rows
        (the oracle is only used to express a score as % of the oracle)."""
        if self._norm is None:
            p = os.path.join(ROOT, 'medium_tasks', 'results', self.name, 'seed_0.jsonl')
            with open(p) as fh:
                row = json.loads(fh.readline())
            self._norm = (row['teacher_metric'], row['random_metric'], row['metric_name'])
        return self._norm

    def test(self, pol):
        s0 = self.steps
        r = self._episodes(pol, self.test_seeds)
        self.steps = s0                         # TEST is not search cost
        t, rnd, mname = self.norm()
        span = t - rnd if abs(t - rnd) > 1e-9 else 1.0
        return {'metric_name': mname, 'test_metric': float(r.mean()),
                'test_std': float(r.std(ddof=1)),
                'test_per_episode': [float(x) for x in r],
                'pct_of_oracle': 100.0 * (r.mean() - rnd) / span,
                'oracle_metric': t, 'random_metric': rnd,
                'n_test': len(self.test_seeds)}


class TetrisAdapter:
    def __init__(self):
        os.environ['EML_TETRIS_ENV'] = 'garbage'
        sys.path.insert(0, os.path.join(ROOT, 'tetris'))
        import config
        import eml_distiller as ed
        assert config.TETRIS_ENV == 'garbage'
        self.config, self.ed = config, ed
        self.name = 'tetris_garbage'
        self.F = config.N_FEATURES
        self.feature_names = tuple(config.FEATURE_NAMES)
        self.spec = dict(population=config.EML_JOINT_POPULATION,
                         generations=config.EML_JOINT_GENERATIONS,
                         elitism=config.EML_JOINT_ELITISM,
                         games=config.EML_INGAME_GAMES,
                         val_games=config.EML_VAL_GAMES,
                         patience=config.EML_JOINT_PATIENCE,
                         max_depth=config.EML_MAX_DEPTH,
                         intensity_floor=0.15, intensity_span=0.8,
                         breed=dict(p_mutate=0.5, p_cross=0.85,
                                    p_cross_mutate=0.4, tournament_k=4),
                         init='seed_population')
        self.maxp = config.EML_INGAME_MAX_PLACEMENTS
        self.train_pool = config.EML_SEED_POOL_TRAIN
        self.val_seeds = ed.pool_slice(config.EML_SEED_POOL_VAL, config.EML_VAL_GAMES)
        self.test_seeds = ed.pool_slice(config.EML_SEED_POOL_TEST, config.EML_TEST_GAMES)
        self.steps = 0

    def make_basis(self, basis_name):
        return self.ed.make_basis(basis_name)

    def sym_fitness(self, tree, f):
        return f

    def _play(self, pol, seeds):
        lines, steps = self.ed.play_episodes(pol, seeds, self.maxp)
        self.steps += int(sum(steps))
        return np.asarray(lines, float), np.asarray(steps, float)

    def train_fitness(self, pols, seeds):
        out = []
        for p in pols:
            la, sa = self._play(p, seeds)
            out.append(la.mean() * 100.0 + sa.mean())
        return np.asarray(out)

    def val(self, pol):
        la, sa = self._play(pol, self.val_seeds)
        return float(la.mean() * 100.0 + sa.mean()), {'val_lines': float(la.mean())}

    def test(self, pol):
        s0 = self.steps
        la, sa = self._play(pol, self.test_seeds)
        self.steps = s0
        return {'metric_name': 'lines', 'test_metric': float(la.mean()),
                'test_std': float(la.std(ddof=1)),
                'test_per_episode': [int(x) for x in la],
                'test_steps': [int(x) for x in sa],
                'test_n_capped': int((sa >= self.maxp).sum()),
                'oracle_metric': 154.5, 'n_test': len(self.test_seeds)}


def _stub_torch_if_missing():
    """flappy eml_distiller imports ga_net (the neural oracle) at module level.
    Oracle-free search never builds that net, so where torch is not installed
    a stub stands in: any attempt to create the oracle raises."""
    try:
        import torch  # noqa: F401
        return
    except ImportError:
        pass
    import types
    torch = types.ModuleType('torch')
    nn = types.ModuleType('torch.nn')
    fn = types.ModuleType('torch.nn.functional')

    class Module:
        def __init__(self, *a, **k):
            raise RuntimeError('torch stub: the neural oracle is not available '
                               'in oracle-free runs')
    nn.Module = Module
    nn.functional = fn
    torch.nn = nn
    torch.Tensor = object
    sys.modules.update({'torch': torch, 'torch.nn': nn, 'torch.nn.functional': fn})


class FlappyAdapter:
    def __init__(self):
        os.environ['EML_FLAPPY_ENV'] = 'ramp'
        sys.path.insert(0, os.path.join(ROOT, 'flappy_bird_with_ai'))
        _stub_torch_if_missing()
        import config
        import eml_distiller as ed
        assert config.FLAPPY_ENV == 'ramp'
        self.config, self.ed = config, ed
        self.name = 'flappy_ramp'
        self.F = config.STATE_SIZE
        self.feature_names = tuple(ed.VAR_NAMES)
        self.spec = dict(population=config.EML_POPULATION,
                         generations=config.EML_GENERATIONS,
                         elitism=config.EML_ELITISM,
                         games=config.EML_INGAME_GAMES,
                         val_games=config.EML_VAL_GAMES,
                         patience=config.EML_PATIENCE,
                         max_depth=config.EML_MAX_DEPTH,
                         intensity_floor=0.1, intensity_span=0.7,
                         breed=dict(p_mutate=0.45, p_cross=0.75,
                                    p_cross_mutate=0.3, tournament_k=5),
                         init='random_force_op')
        self.dp = config.DEPTH_PENALTIES['medium']
        self.train_pool = config.EML_SEED_POOL_TRAIN
        self.val_seeds = ed.pool_slice(config.EML_SEED_POOL_VAL, config.EML_VAL_GAMES)
        self.test_seeds = ed.pool_slice(config.EML_SEED_POOL_TEST, config.EML_TEST_GAMES)
        self.steps = 0

    def make_basis(self, basis_name):
        self.config.EML_BASIS = basis_name
        return self.ed.make_basis()

    def sym_fitness(self, tree, f):
        # flappy evolve_eml: a constant formula scores 0, plus a depth penalty
        if tree.n_unique_vars() == 0:
            return 0.0
        return max(0.0, f - self.dp * tree.depth() * 50.0)

    def _play(self, pol, seeds, max_frames):
        sc, fr = self.ed.play_episodes(pol, seeds, max_frames)
        self.steps += int(sum(fr))
        return np.asarray(sc, float), np.asarray(fr, float)

    def train_fitness(self, pols, seeds):
        out = []
        for p in pols:
            sc, fr = self._play(p, seeds, self.config.GA_MAX_FRAMES)
            out.append(sc.mean() * 100.0 + fr.mean())
        return np.asarray(out)

    def val(self, pol):
        sc, fr = self._play(pol, self.val_seeds, self.config.GA_MAX_FRAMES)
        return float(sc.mean() * 100.0 + fr.mean()), {'val_score': float(sc.mean())}

    def test(self, pol):
        s0 = self.steps
        sc, fr = self._play(pol, self.test_seeds, self.config.EML_TEST_MAX_FRAMES)
        self.steps = s0
        return {'metric_name': 'pipes', 'test_metric': float(sc.mean()),
                'test_std': float(sc.std(ddof=1)),
                'test_per_episode': [int(x) for x in sc],
                'oracle_metric': 58.3, 'n_test': len(self.test_seeds)}


def make_adapter(name):
    if name in MEDIUM:
        return MediumAdapter(name)
    if name == 'tetris_garbage':
        return TetrisAdapter()
    if name == 'flappy_ramp':
        return FlappyAdapter()
    raise ValueError(name)
