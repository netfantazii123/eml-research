"""Tetris GAME-phase hooks: the 'eml' variant is the unpatched evolve_ingame,
the interventions change the run, and a killed + resumed intervention run
equals an uninterrupted one (tiny budget; each game in a child process)."""
import json
import os
import subprocess
import sys

TESTS = os.path.dirname(os.path.abspath(__file__))
CHILD = os.path.join(TESTS, 'tetris_child.py')


def _run(mode, ck, kill_after=0):
    cmd = [sys.executable, CHILD, mode, ck] + ([str(kill_after)] if kill_after else [])
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if kill_after:
        assert p.returncode == 137, p.stderr
        return None
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_eml_variant_is_unpatched(tmp_path):
    a = _run('orig', '-')
    b = _run('eml', str(tmp_path / 'ck'))
    assert a['key'] == b['key']
    assert a['history'] == b['history']
    assert a['val_history'] == b['val_history']
    # 6 generations x 10 trees x 1 game
    assert b['state']['episodes'] == 60 and b['state']['accept'] == [0, 0]


def test_const_mixed_kill_and_resume(tmp_path):
    ref = _run('eml_const_mixed', str(tmp_path / 'ref'))
    assert ref['state']['accept'][1] > 0          # the ES actually ran
    # budget: (6 + 2*2) x 1 game per generation, unless a top tree had no
    # constants to tune
    assert ref['state']['episodes'] <= 6 * 10
    orig = _run('orig', '-')
    assert ref['history'] != orig['history']      # and changed the run
    ck = str(tmp_path / 'run')
    _run('eml_const_mixed', ck, kill_after=33)    # dies inside generation ~3
    res = _run('eml_const_mixed', ck)
    assert res['resumed']
    for k in ('key', 'history', 'val_history', 'val', 'state'):
        assert res[k] == ref[k], k


def test_fidelity_memo_survives_clear():
    """Regression: the memo was cleared AFTER storing, then read -> KeyError."""
    import sys as _s
    _s.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import numpy as _np
    import common
    from emlcore import make_basis
    from emlcore.node import Node
    b = make_basis('classic', 2)
    X = _np.random.default_rng(0).normal(size=(50, 2))
    fid = common.binary_fidelity_fn(X, _np.random.default_rng(1).random(50))
    for i in range(50_010):
        fid(Node.const(b, float(i)))
