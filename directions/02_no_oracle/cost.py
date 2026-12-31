"""
cost.py — what each route costs, in wall time on one core and in episodes.

Route with an oracle = train the oracle + DATA phase + GAME phase.
Route without       = the search alone.
Oracle training costs come from the model metadata files; the pipeline's
DATA+GAME time is the fit_sec of the controls study. All times are single
process wall clock (the cloud machine and the PC differ, so the host is
listed for the runs of this direction).

    python directions/02_no_oracle/cost.py > directions/02_no_oracle/COST.md
"""
from __future__ import annotations

import collections
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from aggregate import ROOT, MEDIUM, controls, load, pct, LABEL   # noqa: E402

MATCHED = '_p3.3334g3.75k1.5'


def oracle_cost(task):
    if task in MEDIUM:
        d = json.load(open(f'{ROOT}/medium_tasks/models/{task}_oracle.json'))
        eps = d['P'] * d['generations_run'] * d['games']
        return d['elapsed_sec'], eps, f"ES, P={d['P']}, {d['generations_run']} пок., {d['games']} игр"
    if task == 'tetris_garbage':
        d = json.load(open(f'{ROOT}/tetris/models/garbage_ppo.meta.json'))
        return d['elapsed_min'] * 60, None, f"PPO, {d['total_steps'] / 1e6:.1f} M шагов"
    d = json.load(open(f'{ROOT}/flappy_bird_with_ai/models/ramp_ga.meta.json'))
    eps = d['population'] * d['generations_run'] * d['games_per_eval']
    return d['elapsed_sec'], eps, f"GA, P={d['population']}, {d['generations_run']} пок."


def episodes(r):
    s = r['spec']
    return r['generations_run'] * s['population'] * s['games']


def main():
    print('# Цена: маршрут с оракулом против поиска без оракула\n')
    print('Время в минутах на один сид в одном процессе. Эпизоды поиска = поколения × '
          'популяция × TRAIN-игры (без VAL). Качество на TEST: % от оракула для средних задач, '
          'линии и трубы для игр.\n')
    print('| задача | обучение оракула | + DATA+GAME (классика) | итого с оракулом, мин | '
          'качество с оракулом (классика) | без оракула: метод | мин | эпизодов, тыс. | качество |')
    print('|---|---|---|---|---|---|---|---|---|')
    for task in ('tetris_garbage', 'flappy_ramp') + MEDIUM:
        osec, oeps, odesc = oracle_cost(task)
        ctrl = controls(task)
        med = task in MEDIUM
        c = ctrl.get('classic', {})
        if not c:
            continue
        pipe_min = np.mean([r['sec'] for r in c.values()]) / 60
        q = np.mean([(r['pct'] if med else r['test_metric']) for r in c.values()])
        rows = load(task)
        first = True
        for var in ('sym_classic', 'sym_eml', 'cem_mlp', 'sym_classic' + MATCHED,
                    'sym_eml' + MATCHED, 'cem_mlp' + MATCHED):
            rs = list(rows.get(var, {}).values())
            if not rs:
                continue
            base = var.split('_p')[0]
            lab = LABEL[base] + (' [бюджет оракула]' if var != base else '')
            qq = np.mean([(pct(task, r) if med else r['test_metric']) for r in rs])
            lead = (f'| {task} | {osec / 60:.0f} мин ({odesc}' +
                    (f', {oeps / 1e3:.0f} тыс. эп.' if oeps else '') + ') | '
                    f'{pipe_min:.0f} | {osec / 60 + pipe_min:.0f} | {q:.1f} |') if first else \
                '| | | | | |'
            first = False
            print(f'{lead} {lab} (n={len(rs)}) | {np.mean([r["search_sec"] for r in rs]) / 60:.1f} | '
                  f'{np.mean([episodes(r) for r in rs]) / 1e3:.0f} | {qq:.1f} |')
    hosts = collections.Counter(r.get('host') for t in ('tetris_garbage', 'flappy_ramp') + MEDIUM
                                for v in load(t).values() for r in v.values())
    print('\nМашины, на которых считались прогоны направления: ' +
          ', '.join(f'{h} ({n})' for h, n in hosts.items()))


if __name__ == '__main__':
    main()
