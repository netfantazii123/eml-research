"""
best_of_k.py — what K independent base_full runs per seed, picked by VAL, would
give (K times the budget). Uses the 3 GAME seeds per DATA seed (s, s+100,
s+200) of the two-factor runs; no new runs. For K=1 the mean over the three
single runs is shown. Medium tasks, start eml, TEST500 in % of the oracle.
    python best_of_k.py
"""
import glob, itertools, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
print('| задача | K=1: среднее ± std по сидам (худший) | K=2 по VAL | K=3 по VAL | K=3, если бы брали лучший по TEST (потолок) |')
print('|---|---|---|---|---|')
for t in ('dock', 'swingup', 'highway', 'forager'):
    runs = {}
    for f in glob.glob(f'{HERE}/results/{t}/eml/base_full/seed_*.json'):
        r = json.load(open(f))
        runs.setdefault(r['seed'], []).append((r['val'], r['pct500_of_teacher']))
    runs = {s: v for s, v in runs.items() if len(v) == 3}
    if len(runs) < 3:
        continue
    S = sorted(runs)
    def stat(a):
        a = np.array(a); return f'{a.mean():.1f} ± {a.std(ddof=1):.1f} ({a.min():.1f})'
    k1 = [np.mean([x[1] for x in runs[s]]) for s in S]
    k1sd = np.mean([np.std([runs[s][i][1] for s in S], ddof=1) for i in range(3)])
    k1min = np.mean([min(runs[s][i][1] for s in S) for i in range(3)])
    k2 = []
    for pair in itertools.combinations(range(3), 2):
        k2.append([max((runs[s][i] for i in pair), key=lambda x: x[0])[1] for s in S])
    k2m = np.mean([np.mean(a) for a in k2]); k2sd = np.mean([np.std(a, ddof=1) for a in k2])
    k2min = np.mean([min(a) for a in k2])
    k3 = [max(runs[s], key=lambda x: x[0])[1] for s in S]
    orc = [max(x[1] for x in runs[s]) for s in S]
    print(f'| {t} ({len(S)} сидов) | {np.mean(k1):.1f} ± {k1sd:.1f} ({k1min:.1f}) | '
          f'{k2m:.1f} ± {k2sd:.1f} ({k2min:.1f}) | {stat(k3)} | {stat(orc)} |')
