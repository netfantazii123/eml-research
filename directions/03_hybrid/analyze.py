"""
analyze.py — tables of direction 3 (hybrid basis) from the raw results.

Every seed that finished is in the tables; nothing is filtered. Baselines are
the CONTROLS.md rows (same seeds, same budget):
  seed_study/results/{tetris_garbage,flappy_ramp}_{eml,classic}/seed_*.json
  medium_tasks/results/<task>/seed_*.jsonl  (eml_task, classic_task, eml_data, classic_gp)
Hybrid runs: directions/03_hybrid/results/...

    python directions/03_hybrid/analyze.py            # writes results/TABLES.md, summary.json

EML "survival" is counted on the final formula after constant folding: an EML
node whose subtree has no variable only spells a constant, so it is not counted
as used. Enrichment = share of EML among operator nodes / share of EML among
the operators the search offers (1/8 for hybrid, 1/2 for hybrid_eq). Above 1
means selection kept EML more often than mutation proposed it.
"""
from __future__ import annotations

import collections
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import hybrid_basis as HB  # noqa: E402
from emlcore import make_basis, Node  # noqa: E402
from emlcore.search import fold_constants, collect_nodes  # noqa: E402

RES = os.path.join(HERE, 'results')
ARMS = ('eml', 'classic', 'hybrid', 'hybrid_eq')
LABEL = {'eml': 'EML', 'classic': 'классика', 'hybrid': 'гибрид (EML 1/8)',
         'hybrid_eq': 'гибрид (EML 1/2)'}
MEDIUM = ('dock', 'swingup', 'highway', 'forager')


def ms(v):
    v = np.asarray(v, float)
    return f'{v.mean():.1f} ± {v.std(ddof=1):.1f}' if len(v) > 1 else f'{v.mean():.1f}'


def tree_of(d, basis_name):
    return Node.from_dict(d, make_basis(basis_name, 64))


def op_profile(tree):
    """Operator counts before and after folding constant subtrees."""
    raw = collections.Counter(n.op.name for n in collect_nodes(tree) if n.kind == 'op')
    live = collections.Counter(n.op.name for n in collect_nodes(fold_constants(tree))
                               if n.kind == 'op')
    return raw, live


def load_games():
    """{task: {arm: {seed: row}}} with row = {'score', 'tree'(hybrid only), ...}."""
    out = {}
    for task, key, src in (('tetris_garbage', 'test_lines', 'tetris'),
                           ('flappy_ramp', 'test_score', 'flappy')):
        out[task] = {}
        for arm in ARMS:
            base = (os.path.join(ROOT, 'seed_study', 'results', f'{task}_{arm}')
                    if arm in ('eml', 'classic') else os.path.join(RES, f'{task}_{arm}'))
            rows = {}
            for f in sorted(glob.glob(os.path.join(base, 'seed_*.json'))):
                r = json.load(open(f))
                s = r['ga_seed']
                tree = None
                if 'tree' in r:
                    tree = r['tree']
                else:
                    ff = os.path.join(base, f'formula_s{s}.json')
                    if os.path.exists(ff):
                        tree = json.load(open(ff))['trees'][0]
                rows[s] = {'score': r[key], 'tree': tree, 'size': r['size'],
                           'fit_sec': r['fit_sec'],
                           'n_tr': r.get('static', {}).get('n_transcendental')}
            if rows:
                out[task][arm] = rows
    return out


def load_medium():
    out = {t: {} for t in MEDIUM}
    meth = {'eml': 'eml_task', 'classic': 'classic_task', 'hybrid': 'hybrid_task',
            'hybrid_eq': 'hybrid_eq_task'}
    data_meth = {'eml': 'eml_data', 'classic': 'classic_gp', 'hybrid': 'hybrid_gp',
                 'hybrid_eq': 'hybrid_eq_gp'}
    for t in MEDIUM:
        rows = []
        for f in glob.glob(os.path.join(ROOT, 'medium_tasks', 'results', t, 'seed_*.jsonl')) + \
                glob.glob(os.path.join(RES, 'medium', t, 'seed_*.jsonl')):
            rows += [json.loads(l) for l in open(f) if l.strip()]
        for arm in ARMS:
            for kind, m in (('full', meth[arm]), ('data', data_meth[arm])):
                d = {r['seed']: {'score': r['pct_of_teacher'], 'tree': r.get('tree'),
                                 'size': r.get('size'), 'fit_sec': r['fit_sec'],
                                 'n_tr': r.get('transcendental')}
                     for r in rows if r['method'] == m}
                if d:
                    out[t].setdefault(kind, {})[arm] = d
    return out


def paired(a: dict, b: dict):
    s = sorted(set(a) & set(b))
    if len(s) < 2:
        return None
    x = np.array([a[i]['score'] for i in s])
    y = np.array([b[i]['score'] for i in s])
    diff = x - y
    try:
        p = stats.wilcoxon(x, y).pvalue if np.any(diff != 0) else 1.0
    except ValueError:
        p = float('nan')
    return {'n': len(s), 'mean_diff': float(diff.mean()),
            'wins': int((diff > 0).sum()), 'losses': int((diff < 0).sum()),
            'p_wilcoxon': float(p)}


def survival(rows: dict, arm: str):
    prior = HB.p_eml(make_basis(arm, 4))
    per = []
    for s, r in sorted(rows.items()):
        if r['tree'] is None:
            continue
        raw, live = op_profile(tree_of(r['tree'], arm))
        n_raw, n_live = sum(raw.values()), sum(live.values())
        per.append({'seed': s, 'eml_raw': raw.get('eml', 0), 'ops_raw': n_raw,
                    'eml_live': live.get('eml', 0), 'ops_live': n_live,
                    'live_ops': dict(live), 'score': r['score']})
    if not per:
        return None
    eml_l = sum(p['eml_live'] for p in per)
    ops_l = sum(p['ops_live'] for p in per)
    share = eml_l / ops_l if ops_l else 0.0
    return {'prior': prior, 'n_runs': len(per),
            'runs_with_live_eml': sum(p['eml_live'] > 0 for p in per),
            'share_live': share, 'enrichment': share / prior if prior else None,
            'share_raw': (sum(p['eml_raw'] for p in per) /
                          max(1, sum(p['ops_raw'] for p in per))),
            'per_seed': per}


def main():
    games = load_games()
    med = load_medium()
    L = []
    summary = {'games': {}, 'medium': {}}
    L.append('# Направление 3: гибридный базис — таблицы\n')
    L.append('Генерируется `python directions/03_hybrid/analyze.py`. Все досчитанные '
             'сиды, ничего не исключено. EML и классика — строки CONTROLS.md '
             '(те же сиды и бюджет).\n')

    def block(title, unit, arms_rows):
        L.append(f'\n## {title}\n')
        L.append(f'| базис | сидов | TEST, {unit} | худший / лучший | узлов | трансц. | fit, мин |')
        L.append('|---|---|---|---|---|---|---|')
        for arm in ARMS:
            if arm not in arms_rows:
                continue
            r = arms_rows[arm]
            v = [x['score'] for x in r.values()]
            tr = [x['n_tr'] for x in r.values() if x['n_tr'] is not None]
            L.append(f'| {LABEL[arm]} | {len(v)} | {ms(v)} | {min(v):.1f} / {max(v):.1f} | '
                     f'{np.mean([x["size"] for x in r.values()]):.0f} | '
                     f'{np.mean(tr):.0f} | ' if tr else
                     f'| {LABEL[arm]} | {len(v)} | {ms(v)} | {min(v):.1f} / {max(v):.1f} | '
                     f'{np.mean([x["size"] for x in r.values()]):.0f} | — | ')
            L[-1] += f'{np.mean([x["fit_sec"] for x in r.values()]) / 60:.0f} |'
        comp = {}
        L.append('\nПарные сравнения по одним и тем же сидам (Wilcoxon):\n')
        L.append('| сравнение | сидов | средняя разница | побед / поражений | p |')
        L.append('|---|---|---|---|---|')
        for h in ('hybrid', 'hybrid_eq'):
            for b in ('eml', 'classic'):
                if h in arms_rows and b in arms_rows:
                    c = paired(arms_rows[h], arms_rows[b])
                    if c:
                        comp[f'{h}-{b}'] = c
                        L.append(f'| {LABEL[h]} − {LABEL[b]} | {c["n"]} | {c["mean_diff"]:+.1f} | '
                                 f'{c["wins"]} / {c["losses"]} | {c["p_wilcoxon"]:.3f} |')
        surv = {}
        for h in ('hybrid', 'hybrid_eq'):
            if h in arms_rows:
                sv = survival(arms_rows[h], h)
                if sv:
                    surv[h] = sv
        if surv:
            L.append('\nEML в лучших формулах (после свёртки констант):\n')
            L.append('| базис | прогонов | с живым EML | доля EML среди операторов | '
                     'доля в предложениях поиска | обогащение |')
            L.append('|---|---|---|---|---|---|')
            for h, sv in surv.items():
                L.append(f'| {LABEL[h]} | {sv["n_runs"]} | {sv["runs_with_live_eml"]} | '
                         f'{sv["share_live"]:.2f} (до свёртки {sv["share_raw"]:.2f}) | '
                         f'{sv["prior"]:.3f} | {sv["enrichment"]:.2f} |')
        seeds = sorted(set().union(*[set(r) for r in arms_rows.values()]))
        L.append('\nПо сидам:\n')
        L.append('| сид | ' + ' | '.join(LABEL[a] for a in ARMS if a in arms_rows) + ' |')
        L.append('|---' * (1 + sum(a in arms_rows for a in ARMS)) + '|')
        for s in seeds:
            L.append(f'| {s} | ' + ' | '.join(
                (f'{arms_rows[a][s]["score"]:.1f}' if s in arms_rows[a] else '—')
                for a in ARMS if a in arms_rows) + ' |')
        return {'comparisons': comp,
                'survival': {h: {k: v for k, v in sv.items() if k != 'per_seed'}
                             for h, sv in surv.items()},
                'means': {a: float(np.mean([x['score'] for x in r.values()]))
                          for a, r in arms_rows.items()},
                'n': {a: len(r) for a, r in arms_rows.items()}}

    summary['games']['tetris_garbage'] = block(
        'Tetris, профиль garbage (оракул 154.5 линии)', 'линии', games['tetris_garbage'])
    summary['games']['flappy_ramp'] = block(
        'Flappy, профиль ramp (оракул 58.3 трубы)', 'трубы', games['flappy_ramp'])
    for t in MEDIUM:
        summary['medium'][t] = block(f'Средняя задача {t}: полный пайплайн', '% от оракула',
                                     med[t].get('full', {}))
        if med[t].get('data'):
            L.append(f'\n{t}, только DATA-фаза (% от оракула): ' + ', '.join(
                f'{LABEL[a]} {ms([x["score"] for x in r.values()])} ({len(r)})'
                for a, r in med[t]['data'].items()))

    # Which live operators the hybrid formulas use, pooled over everything.
    L.append('\n## Какие операторы остаются в гибридных формулах (живые, после свёртки)\n')
    pool = {h: collections.Counter() for h in ('hybrid', 'hybrid_eq')}
    for rows in list(games.values()) + [med[t].get('full', {}) for t in MEDIUM]:
        for h in pool:
            if h in rows:
                for r in rows[h].values():
                    if r['tree'] is not None:
                        pool[h].update(op_profile(tree_of(r['tree'], h))[1])
    for h, c in pool.items():
        tot = sum(c.values())
        if tot:
            L.append(f'- {LABEL[h]}: ' + ', '.join(f'{k} {v / tot:.0%}'
                                                    for k, v in c.most_common()))
    with open(os.path.join(RES, 'TABLES.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    with open(os.path.join(RES, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
