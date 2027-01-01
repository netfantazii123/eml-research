"""Kill / resume: a run stopped after generation k and resumed from its
checkpoint gives the same result, bit for bit, as an uninterrupted run; and the
'base' variant reproduces medium_tasks.game.game_phase."""
import os
import random
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

from emlcore import make_basis                       # noqa: E402
from medium_tasks.game import game_phase             # noqa: E402
from medium_tasks.tasks import TASKS                 # noqa: E402
from stab import ga                                   # noqa: E402
from stab.medium import MediumProblem                 # noqa: E402


def _setup(seed=1):
    task = TASKS['dock']()
    basis = make_basis('eml', 2, task.feature_names, max_depth=6)
    random.seed(seed); np.random.seed(seed)
    return task, basis


def _small(**kw):
    return ga.Variant(population=12, generations=6, games=2, elitism=2, **kw)


def test_base_reproduces_game_phase():
    task, basis = _setup()
    ref = game_phase(task, basis, None, population=12, generations=6,
                     elitism=2, games=2)
    task, basis = _setup()
    got = ga.run(MediumProblem(task), basis, None, _small())
    assert got['best_tree'].key() == ref['best_tree'].key()
    assert got['best_val'] == ref['best_val']


@pytest.mark.parametrize('kw', [{}, {'islands': 3, 'migrate_every': 2},
                                {'segments': 2, 'patience': 0},
                                {'restart_stale': 1, 'patience': 0},
                                {'islands': 2, 'val_all': True, 'budget': 150,
                                 'patience': 0}])
def test_kill_resume_identical(tmp_path, kw):
    task, basis = _setup()
    full = ga.run(MediumProblem(task), basis, None, _small(**kw))
    ck = str(tmp_path / 'ck.json')
    task, basis = _setup()
    with pytest.raises(SystemExit):
        ga.run(MediumProblem(task), basis, None, _small(**kw), ckpt_path=ck,
               stop_after=2)
    random.seed(999); np.random.seed(999)          # resume must not depend on this
    res = ga.run(MediumProblem(task), basis, None, _small(**kw), ckpt_path=ck)
    assert res['best_tree'].key() == full['best_tree'].key()
    assert res['best_val'] == full['best_val']
    assert res['history'] == full['history']
    assert res['train_episodes'] == full['train_episodes']


def test_equal_train_budget():
    for name, v in ga.VARIANTS.items():
        assert v['population'] * v['games'] == 240, name
        assert v['generations'] == 40 or v['budget'], name
