"""Analyse tools/gran_diag.py output (round 2: per-episode clustering granularity).
Rule parameters are chosen on COCO trn fold 0 only and then read off on COCO trn fold 1
and LVIS trn fold 0 (held out inside the training data).
Usage: python tools/gran_analyze.py output/creative/gran_diag.json
"""
import json, sys
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr

rows = json.load(open(sys.argv[1]))
TAUS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
groups = sorted({(r['ds'], r['fold']) for r in rows})


def miou(pick):
    by = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    for r in rows:
        t = pick(r)
        a = by[(r['ds'], r['fold'])][r['cls']]
        a[0] += r[f'i_{t}']; a[1] += r[f'u_{t}']
    return {g: 100 * np.mean([i / u if u else 1.0 for i, u in c.values()]) for g, c in by.items()}


iou = lambda r, t: r[f'i_{t}'] / r[f'u_{t}'] if r[f'u_{t}'] else 1.0
pair = lambda r, a, b: r['pair_iou'][f'{min(a, b)}_{max(a, b)}'] if a != b else 1.0


def stab(r, t, d=1):
    i = TAUS.index(t)
    nb = [TAUS[j] for j in range(i - d, i + d + 1) if 0 <= j < len(TAUS) and j != i]
    return np.mean([pair(r, t, x) for x in nb])


def show(name, pick):
    p = miou(pick)
    print(f'{name:38s}' + ''.join(f'{p[g]:9.1f}' for g in groups) + f'{np.mean([p[g] for g in groups[1:]]):10.1f}')
    return p


print(f'{len(rows)} episodes')
print(f'{"rule":38s}' + ''.join(f'{g[0][:4]}{g[1]:>5}' for g in groups) + '   held-out')
for t in TAUS:
    show(f'fixed tau {t}' + ('  (current)' if t == 0.6 else ''), lambda r, t=t: t)
show('oracle tau per episode', lambda r: max(TAUS, key=lambda t: (iou(r, t), t == 0.6)))

print('\n-- 2a: coarsest tau whose reference clusters stay pure (purity >= p)')
for p in (0.5, 0.7, 0.8, 0.9, 0.95):
    show(f'purity >= {p}', lambda r, p=p: max([t for t in TAUS if r['purity'][str(t)] >= p] or [0.6]))

print('\n-- 2b: most stable tau (mean IoU with neighbouring cuts)')
for d in (1, 2):
    show(f'max stability, window {d}', lambda r, d=d: max(TAUS, key=lambda t: (stab(r, t, d), t == 0.6)))
for q in (0.8, 0.9, 0.95):
    show(f'coarsest tau with IoU(tau,0.6) >= {q}',
         lambda r, q=q: max([t for t in TAUS if t >= 0.6 and pair(r, t, 0.6) >= q] or [0.6]))
    show(f'coarsest tau with stability >= {q}',
         lambda r, q=q: max([t for t in TAUS if stab(r, t) >= q] or [0.6]))

# does the signal at least correlate with which tau is best?
best = np.array([max(TAUS, key=lambda t: (iou(r, t), t == 0.6)) for r in rows])
pur = np.array([np.mean([r['purity'][str(t)] for t in TAUS]) for r in rows])
print(f'\nSpearman(best tau, mean reference purity) = {spearmanr(best, pur)[0]:.3f}')
ga = np.array([r['gt_area'] for r in rows])
print(f'Spearman(best tau, target area)           = {spearmanr(best, ga)[0]:.3f}')
gain = np.array([max(iou(r, t) for t in TAUS) - iou(r, 0.6) for r in rows])
print(f'episodes where some tau beats 0.6 by > 0.1 IoU: {(gain > 0.1).sum()} / {len(rows)}')
