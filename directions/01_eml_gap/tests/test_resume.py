"""A GAME phase killed mid-run and resumed equals an uninterrupted run, and
gap_game with every option off equals medium_tasks.game.game_phase."""
import json
import os
import random
import signal
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from emlcore import make_basis                       # noqa: E402
from medium_tasks.game import game_phase             # noqa: E402
from medium_tasks.tasks import TASKS                 # noqa: E402
from gap_game import game_phase_ext                  # noqa: E402

KW = dict(population=16, generations=8, games=2, val_games=4)


def _basis(task):
    return make_basis('eml', len(task.feature_names), task.feature_names,
                      max_depth=6)


def test_matches_original():
    task = TASKS['dock']()
    random.seed(3); np.random.seed(3)
    a = game_phase(task, _basis(task), None, **KW)
    random.seed(3); np.random.seed(3)
    b = game_phase_ext(task, _basis(task), None, **KW)
    assert a['best_tree'].key() == b['best_tree'].key()
    assert a['best_val'] == b['best_val']
    assert [h['val'] for h in a['history']] == [h['val'] for h in b['history']]


CHILD = r'''
import os, sys, random, json, time
import numpy as np
sys.path.insert(0, {root!r}); sys.path.insert(0, {here!r})
from emlcore import make_basis
from medium_tasks.tasks import TASKS
from gap_game import game_phase_ext
import gap_game
task = TASKS['dock']()
basis = make_basis('eml', 2, task.feature_names, max_depth=6)
orig = gap_game._score_population
def slow(*a, **k):
    time.sleep(float(os.environ.get('SLOW', '0')))
    return orig(*a, **k)
gap_game._score_population = slow
random.seed(5); np.random.seed(5)
g = game_phase_ext(task, basis, None, population=16, generations=8, games=2,
                   val_games=4, const_opt={{'m': 2, 'steps': 2}},
                   ckpt_path=sys.argv[1])
print(json.dumps({{'key': g['best_tree'].key(), 'val': g['best_val'],
                  'eps': g['episodes']}}))
'''


def _child(tmp, ck, slow='0', kill_after=None):
    src = os.path.join(tmp, 'child.py')
    with open(src, 'w') as f:
        f.write(CHILD.format(root=ROOT, here=HERE))
    env = dict(os.environ, SLOW=slow)
    p = subprocess.Popen([sys.executable, src, ck], stdout=subprocess.PIPE,
                         env=env, text=True)
    if kill_after is not None:
        time.sleep(kill_after)
        p.send_signal(signal.SIGKILL)
        p.wait()
        return None
    out, _ = p.communicate()
    return json.loads(out.strip().splitlines()[-1])


def test_kill_and_resume(tmp_path):
    ref = _child(str(tmp_path), str(tmp_path / 'ref.json'))
    ck = str(tmp_path / 'run.json')
    _child(str(tmp_path), ck, slow='0.6', kill_after=4)   # killed mid-run
    st = json.load(open(ck))
    assert 0 < st['gen'] < 8 and not st['done']
    res = _child(str(tmp_path), ck)
    assert res == ref
