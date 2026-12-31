"""
tetris_game.py — the two interventions injected into tetris/eml_distiller's
GAME phase (evolve_ingame) without editing it.

Import AFTER the tetris directory is on sys.path and EML_TETRIS_ENV is set
(run_tetris.py does both). install() replaces two module globals of
eml_distiller, which evolve_ingame looks up at call time:

  _run_control   For the 'game' phase only: the signature gains the variant
                 spec (a checkpoint of another variant is refused, not
                 silently continued), latest.json is written every generation
                 instead of every 10, and run.top / run.finish are wrapped so
                 the hooks learn the generation index and their own state
                 (episode count, ES accept counts, per-formula ES step sizes)
                 travels inside the eml_distiller checkpoint ('extra'), so a
                 resumed run continues bit-identically.
  _ingame_scores Called once per generation with the population list itself.
                 The wrapper scores it with the original function, then
                   mixed: fitness = (f - lo)/(hi - lo) + lam(gen) * fidelity;
                   const: the top m get `steps` (1+1)-ES steps on all their
                          constants, every candidate scored on THIS
                          generation's seeds; an accepted candidate replaces
                          the tree IN the population list (evolve_ingame ranks
                          the list it passed in, right after this call).
                 evolve_ingame then ranks, re-scores the champion on VAL (pure
                 game score, untouched), and breeds as usual.

With no option set the wrapper returns the original scores unchanged and
consumes no randomness, so the run is the unpatched one (tests check this).
The population shrink of the const variants is the caller's job
(config.EML_JOINT_POPULATION).
"""

from __future__ import annotations

import copy

import config
import eml_distiller as ED
from emlcore import checkpoint

from common import lam_schedule, tune_top


class GameHooks:
    def __init__(self, spec, *, fid=None, norm=None, generations=None,
                 every_gen_checkpoint=True):
        self.spec = spec
        const = dict(spec.get('const') or {})
        self.m = int(const.get('m', 0))
        self.steps = int(const.get('steps', 0))
        self.sigma0 = float(const.get('sigma', 0.3))
        self.mixed = spec.get('mixed')
        if self.mixed and (fid is None or norm is None):
            raise ValueError('mixed fitness needs fid and norm')
        self.fid = fid
        self.norm = norm
        if generations is None:
            generations = config.EML_JOINT_GENERATIONS
        self.lam_at = lam_schedule(self.mixed, generations)
        self.every_gen = every_gen_checkpoint
        self.state = self._fresh_state()
        self.gen = None
        self.active = False
        self.lam_log = {}
        self._orig = None

    @staticmethod
    def _fresh_state():
        return {'episodes': 0, 'accept': [0, 0], 'sig': {}, 'tune_evals': 0}

    # ── installation ──────────────────────────────────────────────────────
    def install(self):
        if self._orig is not None:
            return self
        if getattr(config, 'EML_PARETO_REFINE', False):
            # refine would run extra GAME phases through the same hooks
            raise RuntimeError('EML_PARETO_REFINE must be off')
        self._orig = (ED._run_control, ED._ingame_scores)
        ED._run_control = self._run_control
        ED._ingame_scores = self._ingame_scores
        return self

    def uninstall(self):
        if self._orig is not None:
            ED._run_control, ED._ingame_scores = self._orig
            self._orig = None

    # ── _run_control wrapper ─────────────────────────────────────────────
    def _run_control(self, phase, basis, signature, generations, **kw):
        orig_rc = self._orig[0]
        if phase != 'game':
            return orig_rc(phase, basis, signature, generations, **kw)
        signature = dict(signature, gap_spec=_jsonable(self.spec))
        saved_every = getattr(config, 'EML_CHECKPOINT_EVERY', 10)
        if self.every_gen:
            config.EML_CHECKPOINT_EVERY = 1
        try:
            run = orig_rc(phase, basis, signature, generations, **kw)
        finally:
            config.EML_CHECKPOINT_EVERY = saved_every
        self.state = self._fresh_state()
        if run.restored is not None:
            extra = run.restored.get('extra') or {}
            if 'gap' in extra:
                self.state = copy.deepcopy(extra['gap'])
        self.active = True
        hooks = self
        orig_top = run.top

        def top(gen, population, *, counters, rng=None, archive=None,
                extra=None):
            hooks.gen = gen
            ex = dict(extra or {}, gap=copy.deepcopy(hooks.state))
            orig_top(gen, population, counters=counters, rng=rng,
                     archive=archive, extra=ex)

        def finish(population=None, *, counters=None, rng=None, archive=None,
                   next_gen=None):
            hooks.active = False
            if run.ckpt is None:
                return
            if population is None:          # stop / early stop: last top
                cap = run._cap
            else:                           # ran to the end
                cap = checkpoint.capture(
                    next_gen if next_gen is not None else run._gen + 1,
                    population, counters=counters or {}, rng=rng,
                    archive=archive, extra={'gap': copy.deepcopy(hooks.state)})
            if cap is not None:
                run.ckpt.finish(cap)

        run.top = top
        run.finish = finish
        return run

    # ── _ingame_scores wrapper ───────────────────────────────────────────
    def _ingame_scores(self, trees, seeds, max_placements, basis, *,
                       workers=1, cache=None):
        orig = self._orig[1]
        raw = orig(trees, seeds, max_placements, basis, workers=workers,
                   cache=cache)
        if not self.active:
            return raw
        st = self.state
        n_games = len(seeds)
        st['episodes'] += len(trees) * n_games
        lam = self.lam_at(self.gen)
        self.lam_log[self.gen] = lam
        if lam > 0:
            lo, hi = self.norm
            fit = [(r - lo) / (hi - lo) + lam * self.fid(t)
                   for r, t in zip(raw, trees)]
        else:
            fit = list(raw)
        if self.m and self.steps:
            def score(cand):
                r = orig([cand], seeds, max_placements, basis,
                         workers=workers, cache=cache)[0]
                if lam > 0:
                    lo, hi = self.norm
                    return (r - lo) / (hi - lo) + lam * self.fid(cand)
                return r
            n = tune_top(trees, fit, m=self.m, steps=self.steps,
                         sigma0=self.sigma0, lim=basis.const_abs_max,
                         sig=st['sig'], score=score, accept=st['accept'])
            st['episodes'] += n * n_games
            st['tune_evals'] += n
        return fit


def _jsonable(spec):
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in spec.items()}
