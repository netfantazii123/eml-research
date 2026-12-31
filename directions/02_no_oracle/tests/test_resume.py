"""Kill a run, resume it, and get exactly the uninterrupted result.

Two ways to die: os._exit right after a generation's checkpoint, and a real
SIGKILL at an arbitrary moment (mid-generation, possibly mid-write).
"""
import json
import os
import signal
import subprocess
import sys
import time

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(HERE, 'run.py')
ENV = {**os.environ, 'OMP_NUM_THREADS': '1'}


def _run(root, task, method, *extra):
    return subprocess.run([sys.executable, RUN, '--task', task, '--method', method,
                           '--seed', '3', '--root', str(root), '--quiet', *extra],
                          env=ENV, capture_output=True, text=True)


def _result(root, task, method):
    with open(os.path.join(root, 'results', task, method, 'seed_3.json')) as f:
        r = json.load(f)
    return (r['test_per_episode'], r['best_val'], r['policy'],
            r['env_steps_search'], r['generations_run'],
            [h['val'] for h in r['history']])


@pytest.mark.parametrize('method', ['sym_eml', 'cem_mlp'])
def test_exit_after_checkpoint_then_resume(tmp_path, method):
    ref = tmp_path / 'ref'
    assert _run(ref, 'dock', method).returncode == 0
    cut = tmp_path / 'cut'
    p = _run(cut, 'dock', method, '--stop-after-gen', '4')
    assert p.returncode == 3
    assert not os.path.exists(cut / 'results' / 'dock' / method / 'seed_3.json')
    p = _run(cut, 'dock', method)
    assert p.returncode == 0 and '[resume]' not in p.stdout  # quiet hides it
    assert _result(ref, 'dock', method) == _result(cut, 'dock', method)


def test_sigkill_mid_run_then_resume(tmp_path):
    ref = tmp_path / 'ref'
    assert _run(ref, 'swingup', 'sym_classic').returncode == 0
    cut = tmp_path / 'cut'
    for delay in (2.0, 3.3):           # kill twice, at arbitrary moments
        pr = subprocess.Popen([sys.executable, RUN, '--task', 'swingup',
                               '--method', 'sym_classic', '--seed', '3',
                               '--root', str(cut), '--quiet'], env=ENV,
                              stdout=subprocess.DEVNULL)
        time.sleep(delay)
        pr.send_signal(signal.SIGKILL)
        pr.wait()
    assert os.path.exists(cut / 'ckpt' / 'swingup' / 'sym_classic' / 'seed_3' / 'state.pkl')
    assert _run(cut, 'swingup', 'sym_classic').returncode == 0
    assert _result(ref, 'swingup', 'sym_classic') == _result(cut, 'swingup', 'sym_classic')


def test_truncated_state_falls_back_to_previous(tmp_path):
    cut = tmp_path / 'cut'
    assert _run(cut, 'dock', 'sym_eml', '--stop-after-gen', '5').returncode == 3
    st = cut / 'ckpt' / 'dock' / 'sym_eml' / 'seed_3' / 'state.pkl'
    data = st.read_bytes()
    st.write_bytes(data[:len(data) // 2])          # a power cut mid-write
    assert _run(cut, 'dock', 'sym_eml').returncode == 0
    ref = tmp_path / 'ref'
    assert _run(ref, 'dock', 'sym_eml').returncode == 0
    assert _result(ref, 'dock', 'sym_eml') == _result(cut, 'dock', 'sym_eml')
