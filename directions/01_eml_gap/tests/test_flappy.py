"""flappy_evolve.evolve_eml_ckpt: with options off it is the original
evolve_eml bit for bit (with and without the DATA phase); a run killed
mid-generation and resumed from its checkpoint equals an uninterrupted one
(tiny budget; each run in a child process)."""
import json
import os
import subprocess
import sys

TESTS = os.path.dirname(os.path.abspath(__file__))
CHILD = os.path.join(TESTS, 'flappy_child.py')


def _run(mode, ck='-', kill_after=0):
    cmd = [sys.executable, CHILD, mode, ck] + ([str(kill_after)] if kill_after else [])
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if kill_after:
        assert p.returncode == 137, p.stderr
        return None
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_matches_original(tmp_path):
    for suffix in ('', '_nooracle'):
        a = _run('orig' + suffix)
        b = _run('ckpt' + suffix, str(tmp_path / f'c{suffix}.json'))
        assert a['key'] == b['key'], suffix
        assert a['history'] == b['history'], suffix
        assert a['val'] == b['val'] and a['stop'] == b['stop'], suffix
        assert len(a['history']) > 3


def test_ckpt_kill_and_resume(tmp_path):
    ref = _run('ckpt', str(tmp_path / 'ref.json'))
    ck = str(tmp_path / 'run.json')
    _run('ckpt', ck, kill_after=40)
    st = json.load(open(ck))
    assert 2 < st['gen'] < len(ref['history']) and not st['done']
    res = _run('ckpt', ck)
    assert res['resumed_at'] == st['gen']
    for k in ('key', 'history', 'val', 'stop', 'episodes'):
        assert res[k] == ref[k], k


def test_const_mixed_kill_and_resume(tmp_path):
    ref = _run('const_mixed', str(tmp_path / 'ref.json'))
    assert ref['accept'][1] > 0
    orig = _run('orig')
    assert ref['history'] != orig['history']
    # GAME generations play at most 12 games each (8 trees + 2*2 candidates)
    n_game = sum(h['phase'] == 'GAME' for h in ref['history'])
    assert 0 < ref['episodes'] <= 12 * n_game
    ck = str(tmp_path / 'run.json')
    _run('const_mixed', ck, kill_after=40)
    st = json.load(open(ck))
    assert 2 < st['gen'] and not st['done']
    res = _run('const_mixed', ck)
    assert res['resumed_at'] == st['gen']
    for k in ('key', 'history', 'val', 'stop', 'episodes', 'accept'):
        assert res[k] == ref[k], k
