"""
run.py — one oracle-free search: task x method x GA seed, scored on TEST.

    python directions/02_no_oracle/run.py --task forager --method sym_eml --seed 0
    python directions/02_no_oracle/run.py --task tetris_garbage --method cem_linear --seed 20 --gen-mult 4

Writes  results/<task>/<method>[_p<P>g<G>]/seed_<s>.json   (atomic)
Keeps   ckpt/<task>/<method>[...]/seed_<s>/state.pkl        (every generation)
Re-running the same command resumes from the checkpoint; a finished job exits
at once. Nothing here reads an oracle, its dataset, or its policy.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from adapters import TASKS, make_adapter          # noqa: E402
from engine import METHODS, run_search, replace_retry  # noqa: E402


def variant(method, pm, gm, km=1):
    if pm == 1 and gm == 1 and km == 1:
        return method
    return f'{method}_p{pm:g}g{gm:g}' + (f'k{km:g}' if km != 1 else '')


def paths(task, method, seed, pm=1, gm=1, root=HERE, km=1):
    v = variant(method, pm, gm, km)
    return (os.path.join(root, 'results', task, v, f'seed_{seed}.json'),
            os.path.join(root, 'ckpt', task, v, f'seed_{seed}'))


def _git_rev():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                                       cwd=HERE, text=True).strip()
    except Exception:
        return None


def write_json_atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    replace_retry(tmp, path)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True, choices=TASKS)
    p.add_argument('--method', required=True, choices=METHODS)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--pop-mult', type=float, default=1)
    p.add_argument('--gen-mult', type=float, default=1)
    p.add_argument('--games-mult', type=float, default=1,
                   help='TRAIN games per evaluation multiplier')
    p.add_argument('--root', default=HERE, help='where results/ and ckpt/ live')
    p.add_argument('--quiet', action='store_true')
    p.add_argument('--stop-after-gen', type=int, default=None, help=argparse.SUPPRESS)
    a = p.parse_args(argv)

    res_path, ckpt = paths(a.task, a.method, a.seed, a.pop_mult, a.gen_mult, a.root,
                           a.games_mult)
    if os.path.exists(res_path):
        print(f'{res_path} exists, skipping')
        return 0
    ad = make_adapter(a.task)
    t0 = time.time()
    best, S, info = run_search(ad, a.method, a.seed, ckpt_dir=ckpt,
                               pop_mult=a.pop_mult, gen_mult=a.gen_mult,
                               games_mult=a.games_mult,
                               verbose=not a.quiet, stop_after_gen=a.stop_after_gen)
    c = info['counters']
    test = ad.test(best)
    out = {'task': a.task, 'method': a.method, 'seed': a.seed,
           'variant': variant(a.method, a.pop_mult, a.gen_mult, a.games_mult),
           'games_mult': a.games_mult,
           'pop_mult': a.pop_mult, 'gen_mult': a.gen_mult,
           'uses_oracle': False, 'spec': info['spec'],
           'best_val': c['best_val'], **test, **S.describe(best),
           'policy': S.dump(best),
           'env_steps_search': c['steps'], 'search_sec': c['wall'],
           'generations_run': c['gen'], 'stop_reason': c['stop_reason'],
           'history': c['history'],
           'best_history': c['best_history'],
           'host': platform.node(), 'git': _git_rev(),
           'finished_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
           'last_session_sec': time.time() - t0}
    write_json_atomic(res_path, out)
    print(f'{a.task} {out["variant"]} s{a.seed}: VAL {c["best_val"]:.2f} '
          f'TEST {test["test_metric"]:.2f} ± {test["test_std"]:.2f} '
          f'steps {c["steps"]:.3g} {c["wall"]/60:.1f} min')
    return 0


if __name__ == '__main__':
    sys.exit(main())
