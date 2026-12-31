"""The checkpointed Flappy GA is the original GA, and resuming replays exactly."""
import os
import random
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
os.environ.setdefault('EML_FLAPPY_ENV', 'ramp')
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'flappy_bird_with_ai'))

import hybrid_basis  # noqa: E402,F401
import config  # noqa: E402
import eml_distiller as ED  # noqa: E402
from flappy_ckpt import evolve_eml_ckpt  # noqa: E402
from run_flappy import task_basis  # noqa: E402

KW = dict(generations=14, population_size=24, elitism=3, patience=6,
          verbose=False)


def _data():
    rng = np.random.default_rng(0)
    s = rng.normal(size=(800, config.STATE_SIZE)).astype(np.float32)
    t = (rng.random(800) < 0.3).astype(np.float32)
    return s, t


def _seed(s):
    random.seed(s)
    np.random.seed(s)


@pytest.fixture(autouse=True)
def short_games(monkeypatch):
    monkeypatch.setattr(config, 'GA_MAX_FRAMES', 400)
    monkeypatch.setattr(config, 'EML_VAL_GAMES', 2)
    monkeypatch.setattr(config, 'EML_INGAME_GAMES', 2)


@pytest.mark.parametrize('basis', ['eml', 'classic'])
def test_same_as_original(basis, monkeypatch):
    s, t = _data()
    monkeypatch.setattr(config, 'EML_BASIS', basis)
    _seed(3)
    ref = ED.evolve_eml(s, t, **KW)
    _seed(3)
    new = evolve_eml_ckpt(s, t, make_basis=task_basis(basis), **KW)
    assert new['best_tree'].to_string() == ref['best_tree'].to_string()
    assert new['val_score'] == ref['val_score']
    assert [h['best_fitness'] for h in new['history']] == \
        [h['best_fitness'] for h in ref['history']]


@pytest.mark.parametrize('stop', [1, 7])   # inside DATA phase / inside GAME phase
def test_kill_and_resume_is_exact(stop, tmp_path):
    s, t = _data()
    mk = task_basis('hybrid')
    _seed(5)
    full = evolve_eml_ckpt(s, t, make_basis=mk, **KW)
    d = str(tmp_path / 'ck')
    _seed(5)
    with pytest.raises(SystemExit):
        evolve_eml_ckpt(s, t, make_basis=mk, checkpoint_dir=d, _stop_after=stop,
                        **KW)
    random.seed(999)            # a fresh process: whatever state, it is restored
    np.random.seed(999)
    res = evolve_eml_ckpt(s, t, make_basis=mk, checkpoint_dir=d, **KW)
    assert res['resumed_from_gen'] == stop
    assert res['best_tree'].to_string() == full['best_tree'].to_string()
    assert res['val_score'] == full['val_score']
    assert len(res['history']) == len(full['history'])


def test_resume_refuses_other_run(tmp_path):
    s, t = _data()
    d = str(tmp_path / 'ck')
    _seed(1)
    with pytest.raises(SystemExit):
        evolve_eml_ckpt(s, t, make_basis=task_basis('hybrid'), checkpoint_dir=d,
                        _stop_after=2, **KW)
    with pytest.raises(RuntimeError):
        evolve_eml_ckpt(s, t, make_basis=task_basis('eml'), checkpoint_dir=d, **KW)
