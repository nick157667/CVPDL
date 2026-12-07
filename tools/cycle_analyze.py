"""Analyse tools/cycle_diag.py output (training splits).

Selection rules are scored with the benchmark metric (class-level mIoU = per class
sum(I)/sum(U), averaged over classes, per (dataset, fold)).
  gate        current final method
  oracle      best candidate per episode (upper bound of the pool)
  cyc_all     candidate with the highest cycle score
  cyc_{3}     same, pool restricted to {gate, orig, ss}
  cyc_m{d}    keep gate unless another candidate's cycle score beats it by > d
Also: pairwise accuracy of the cycle score (does it order two candidates whose target IoU
differs by > 0.1 correctly?), and the small-object / scale-mismatch check (hypothesis 2).
Usage: python tools/cycle_analyze.py output/creative/cycle_diag.json
"""
import json, sys, itertools
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr

rows = json.load(open(sys.argv[1]))
K = ['gate', 'orig', 'ss', 'r1', 'r2', 't5', 't7']


def miou(rs, pick):
    by = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    for r in rs:
        k = pick(r)
        a = by[(r['ds'], r['fold'])][r['cls']]
        a[0] += r[f'i_{k}']; a[1] += r[f'u_{k}']
    per = {g: 100 * np.mean([i / u if u else 1.0 for i, u in c.values()]) for g, c in by.items()}
    return per


iou = lambda r, k: r[f'i_{k}'] / r[f'u_{k}'] if r[f'u_{k}'] else 1.0


def rule(name, d=None, pool=K):
    if name == 'gate': return lambda r: 'gate'
    if name == 'oracle': return lambda r: max(pool, key=lambda k: iou(r, k))
    if name == 'cyc': return lambda r: max(pool, key=lambda k: (r[f'c_{k}'], k == 'gate'))
    if name == 'margin':
        def f(r):
            best = max(pool, key=lambda k: r[f'c_{k}'])
            return best if r[f'c_{best}'] > r['c_gate'] + d else 'gate'
        return f


groups = sorted({(r['ds'], r['fold']) for r in rows})
print(f'{len(rows)} episodes; groups {groups}')
rules = [('gate', rule('gate')), ('oracle(all)', rule('oracle')),
         ('oracle{gate,orig,ss}', rule('oracle', pool=['gate', 'orig', 'ss'])),
         ('cyc(all)', rule('cyc')), ('cyc{gate,orig,ss}', rule('cyc', pool=['gate', 'orig', 'ss']))]
rules += [(f'cyc_margin {d}', rule('margin', d)) for d in (0.02, 0.05, 0.1, 0.15, 0.2)]
for k in K:
    rules.append((f'always {k}', (lambda k: lambda r: k)(k)))
print(f'{"rule":24s}' + ''.join(f'{g[0][:4]}{g[1]:>8}' for g in groups) + '    mean')
for name, f in rules:
    per = miou(rows, f)
    print(f'{name:24s}' + ''.join(f'{per[g]:12.1f}' for g in groups) + f'{np.mean(list(per.values())):8.1f}')

# pairwise ordering accuracy of the cycle score
ok = tot = 0
for r in rows:
    for a, b in itertools.combinations(K, 2):
        da = iou(r, a) - iou(r, b)
        if abs(da) > 0.1 and r[f'c_{a}'] != r[f'c_{b}']:
            tot += 1; ok += (da > 0) == (r[f'c_{a}'] > r[f'c_{b}'])
print(f'\ncycle score orders candidate pairs (target IoU differs > 0.1) correctly: {ok}/{tot} = {100 * ok / max(tot, 1):.1f}%')
c = np.array([r['c_gate'] for r in rows]); t = np.array([iou(r, 'gate') for r in rows])
print(f'Spearman(cycle score, target IoU) for the final method: {spearmanr(c, t)[0]:.3f}')

# hypothesis 2: what predicts failure of the original method — target size or scale mismatch?
to = np.array([iou(r, 'orig') for r in rows])
ga = np.array([max(r['gt_area'], 1e-5) for r in rows]); ra = np.array([max(r['ref_area'], 1e-5) for r in rows])
print('\nHypothesis 2 (original method IoU vs object size):')
print(f'  Spearman(IoU, log target area)          = {spearmanr(to, np.log(ga))[0]:.3f}')
print(f'  Spearman(IoU, |log(target/ref area)|)   = {spearmanr(to, np.abs(np.log(ga / ra)))[0]:.3f}')
small = ga < 0.01
for lo, hi in ((0, 1), (1, 2), (2, 10)):
    m = small & (np.abs(np.log10(ga / ra)) >= lo) & (np.abs(np.log10(ga / ra)) < hi)
    if m.sum():
        print(f'  small targets, ref/target area ratio 10^{lo}-10^{hi}: n={m.sum():3d}  mean IoU {100 * to[m].mean():.1f}  fail(<0.1) {100 * (to[m] < 0.1).mean():.0f}%')
