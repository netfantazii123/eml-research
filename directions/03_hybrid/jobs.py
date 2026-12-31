"""
jobs.py — the job list of direction 3 (hybrid basis), in run order.

Same seeds as CONTROLS.md: Tetris garbage GA seeds 20-29, Flappy ramp seeds
0-9, medium tasks seeds 0-9. The order interleaves tasks seed by seed, so a
partial queue already gives every task a few seeds (the short check) before
any task gets all ten.
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(HERE, 'results')
REL = os.path.relpath(HERE, ROOT)

GAME_BASES = ('hybrid', 'hybrid_eq')
MEDIUM_TASKS = ('dock', 'swingup', 'highway', 'forager')
MEDIUM_METHODS = 'hybrid_gp,hybrid_task,hybrid_eq_gp,hybrid_eq_task'


def all_jobs():
    out = []
    for k in range(10):
        for t in MEDIUM_TASKS:
            out.append({'id': f'medium_{t}_s{k}',
                        'result': os.path.join(RES, 'medium', t, f'seed_{k}.done'),
                        'argv': [os.path.join(REL, 'run_medium.py'), '--task', t,
                                 '--seed', str(k), '--methods', MEDIUM_METHODS]})
        for b in GAME_BASES:
            s = 20 + k
            out.append({'id': f'tetris_garbage_{b}_s{s}',
                        'result': os.path.join(RES, f'tetris_garbage_{b}',
                                               f'seed_{s}.json'),
                        'env': {'EML_TETRIS_ENV': 'garbage'},
                        'argv': [os.path.join(REL, 'run_tetris.py'), '--seed', str(s),
                                 '--basis', b, '--out',
                                 os.path.join(RES, f'tetris_garbage_{b}')]})
            out.append({'id': f'flappy_ramp_{b}_s{k}',
                        'result': os.path.join(RES, f'flappy_ramp_{b}', f'seed_{k}.json'),
                        'env': {'EML_FLAPPY_ENV': 'ramp'},
                        'argv': [os.path.join(REL, 'run_flappy.py'), '--seed', str(k),
                                 '--basis', b, '--out',
                                 os.path.join(RES, f'flappy_ramp_{b}')]})
    return out


def is_done(job) -> bool:
    p = job['result']
    if not os.path.exists(p):
        return False
    if p.endswith('.json'):
        try:
            with open(p, encoding='utf-8') as f:
                json.load(f)
        except (OSError, json.JSONDecodeError):
            return False
    return True
