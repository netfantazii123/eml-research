"""Hybrid bases: registered by name, right priors, round-trip, and the medium
runner reproduces a stored CONTROLS row when given the old basis."""
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import hybrid_basis as HB  # noqa: E402
from emlcore import make_basis, search, Node, static_metrics  # noqa: E402


def test_priors_and_ops():
    h = make_basis('hybrid', 4)
    e = make_basis('hybrid_eq', 4)
    assert sorted(h._by_name) == sorted(e._by_name) == \
        ['add', 'div', 'eml', 'exp', 'log', 'mul', 'sub', 'tanh']
    assert HB.p_eml(h) == 1 / 8 and HB.p_eml(e) == 0.5
    assert HB.p_eml(make_basis('eml', 4)) == 1 and HB.p_eml(make_basis('classic', 4)) == 0


def test_sampling_matches_prior():
    e = make_basis('hybrid_eq', 4)
    random.seed(0)
    n = [search.random_op(e).name == 'eml' for _ in range(4000)]
    assert abs(sum(n) / len(n) - 0.5) < 0.03


def test_roundtrip_and_metrics():
    b = make_basis('hybrid', 3)
    random.seed(1)
    for _ in range(50):
        t = search.random_tree(b, 4, force_op=True)
        assert Node.from_dict(t.to_dict(), b).to_string() == t.to_string()
        m = static_metrics(t)
        assert m['n_eml'] == m['ops'].get('eml', 0)


def test_medium_runner_reproduces_controls_row(tmp_path):
    out = str(tmp_path)
    subprocess.check_call([sys.executable, os.path.join(HERE, 'run_medium.py'),
                           '--task', 'dock', '--seed', '0', '--methods',
                           'classic_gp,classic_task', '--out', out], cwd=ROOT)
    new = {json.loads(l)['method']: json.loads(l)
           for l in open(os.path.join(out, 'dock', 'seed_0.jsonl'))}
    old = {json.loads(l)['method']: json.loads(l) for l in open(
        os.path.join(ROOT, 'medium_tasks', 'results', 'dock', 'seed_0.jsonl'))}
    assert new['classic_task']['per_episode'] == old['classic_task']['per_episode']
    assert new['classic_gp']['per_episode'] == old['classic_gp']['per_episode']
    assert os.path.exists(os.path.join(out, 'dock', 'seed_0.done'))
