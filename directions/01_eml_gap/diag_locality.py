"""
diag_locality.py — how smooth is the search landscape around a good formula?

For every final formula of the medium stage (variants eml, classic; all 10
seeds x 4 tasks) draw 40 mutants with the GAME phase's own mutation operator
(search.mutate_tree) at a fine and at a coarse intensity, and score parent and
mutants on the same 8 TRAIN episodes. Reported per basis and task:
  keep90   share of mutants that keep >= 90% of the parent's return above random
  dead     share of mutants at or below the random policy
  better   share of mutants better than the parent
A basis where small edits usually keep most of the score is one a GA can climb;
one where a single edit usually destroys the policy is not.

    python directions/01_eml_gap/diag_locality.py   -> results/locality.json
"""
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from emlcore import make_basis, search              # noqa: E402
from emlcore.node import Node                        # noqa: E402
from medium_tasks import pools                       # noqa: E402
from medium_tasks.game import _score_population      # noqa: E402
from medium_tasks.tasks import TASKS, play           # noqa: E402

N_MUT = 40
SEEDS = pools.slice_(pools.TRAIN, 8, 300)


def main():
    out = os.path.join(HERE, 'results', 'locality.json')
    res = json.load(open(out)) if os.path.exists(out) else {}
    for task_name in ('dock', 'swingup', 'highway', 'forager'):
        task = TASKS[task_name]()
        rr = np.random.default_rng(1)
        rnd = float(play(task, lambda X: rr.random(len(X)), SEEDS).mean())
        for variant in ('eml', 'classic'):
            for seed in range(10):
                key = f'{variant}|{task_name}|{seed}'
                if key in res:
                    continue
                r = json.load(open(os.path.join(HERE, 'results', 'medium', variant,
                                                task_name, f'seed_{seed}.json')))
                basis = make_basis(variant, len(task.feature_names),
                                   task.feature_names, max_depth=6)
                parent = Node.from_dict(r['tree'], basis)
                row = {}
                for inten in (0.15, 0.7):
                    random.seed(seed)
                    muts = [search.mutate_tree(parent, basis, intensity=inten)
                            for _ in range(N_MUT)]
                    sc = _score_population(task, [parent] + muts, SEEDS)
                    sc = np.where(np.isfinite(sc), sc, rnd)
                    p, m = sc[0], sc[1:]
                    gain = p - rnd if p - rnd > 1e-9 else 1e-9
                    row[str(inten)] = {
                        'parent': float(p), 'random': rnd,
                        'keep90': float(np.mean(m - rnd >= 0.9 * gain)),
                        'dead': float(np.mean(m <= rnd)),
                        'better': float(np.mean(m > p)),
                        'rel_median': float(np.median((m - rnd) / gain))}
                res[key] = row
                tmp = out + '.tmp'
                json.dump(res, open(tmp, 'w'), indent=1)
                os.replace(tmp, out)
                print(key, {k: (v['keep90'], v['dead']) for k, v in row.items()},
                      flush=True)


if __name__ == '__main__':
    main()
