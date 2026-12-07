"""Analyse when Self-Support helps/hurts and search a gating rule (training splits only).

Input: JSON from tools/ss_failure_data.py.
1) per-signal AUC for separating 'SS clearly better' (dIoU > 5) from 'clearly worse' (dIoU < -5)
2) for each signal and threshold: class-aggregated mIoU when SS is kept only if the
   signal passes (otherwise the original prediction), averaged over the 4 train folds.
Usage: python tools/ss_failure_analysis.py outputs/analysis/ss_train.json
"""
import json, math, sys
from collections import defaultdict

rows = json.load(open(sys.argv[1]))
SIG = ['a1', 'growth', 'cos_pt_pr', 'ref_core', 'ref_add', 'intra_add', 'cand_add', 'ref_drop', 'n_add']
for r in rows:
    r['iou_o'] = 100 * r['i_o'] / r['u_o'] if r['u_o'] else 100.0
    r['iou_s'] = 100 * r['i_s'] / r['u_s'] if r['u_s'] else 100.0
    r['d'] = r['iou_s'] - r['iou_o']
    ra, rc = r.get('ref_add', float('nan')), r.get('ref_core', float('nan'))
    r['ref_drop'] = rc - ra if not (math.isnan(ra) or math.isnan(rc)) else float('nan')

groups = defaultdict(list)
for r in rows:
    groups[(r['ds'], r['fold'])].append(r)


def miou(rs, use_ss):
    inter, union = defaultdict(float), defaultdict(float)
    for r, s in zip(rs, use_ss):
        t = 's' if s else 'o'
        inter[r['cls']] += r[f'i_{t}']; union[r['cls']] += r[f'u_{t}']
    return 100 * sum(inter[c] / union[c] for c in union if union[c] > 0) / len(union)


def score(rule):
    """mean over the 4 train folds of the mIoU delta vs. original; also per dataset"""
    out = {}
    for k, rs in groups.items():
        out[k] = miou(rs, [rule(r) for r in rs]) - miou(rs, [False] * len(rs))
    coco = (out[('coco', 0)] + out[('coco', 1)]) / 2
    lvis = (out[('lvis', 0)] + out[('lvis', 1)]) / 2
    return (coco + lvis) / 2, coco, lvis


def auc(sig):
    good = [r[sig] for r in rows if r['d'] > 5 and not math.isnan(r.get(sig, float('nan')))]
    bad = [r[sig] for r in rows if r['d'] < -5 and not math.isnan(r.get(sig, float('nan')))]
    if not good or not bad:
        return float('nan'), len(good), len(bad)
    wins = sum((g > b) + 0.5 * (g == b) for g in good for b in bad)
    return wins / (len(good) * len(bad)), len(good), len(bad)


changed = [r for r in rows if abs(r['d']) > 5]
print(f'episodes {len(rows)}; SS clearly better {sum(r["d"] > 5 for r in rows)}, clearly worse {sum(r["d"] < -5 for r in rows)}')
b = score(lambda r: True)
print(f'plain SS vs original (mIoU delta): all {b[0]:+.2f} | COCO {b[1]:+.2f} | LVIS {b[2]:+.2f}\n')

print('signal      AUC(good>bad)  mean(good)  mean(bad)')
for s in SIG:
    a, ng, nb = auc(s)
    g = [r[s] for r in rows if r['d'] > 5 and not math.isnan(r.get(s, float('nan')))]
    bd = [r[s] for r in rows if r['d'] < -5 and not math.isnan(r.get(s, float('nan')))]
    print(f'{s:11s} {a:6.3f}        {sum(g)/max(len(g),1):9.3f}  {sum(bd)/max(len(bd),1):9.3f}')

print('\nbest single-threshold gates (keep SS only if rule holds; NaN = no added region -> keep SS):')
res = []
for s in SIG:
    vals = sorted(r[s] for r in rows if not math.isnan(r.get(s, float('nan'))))
    qs = [vals[int(q * (len(vals) - 1))] for q in [i / 40 for i in range(1, 40)]]
    for t in sorted(set(qs)):
        for direction in ('>=', '<='):
            rule = (lambda r, s=s, t=t, d=direction:
                    math.isnan(r.get(s, float('nan'))) or (r[s] >= t if d == '>=' else r[s] <= t))
            res.append((score(rule), s, direction, t))
res.sort(key=lambda x: -x[0][0])
for (tot, c, l), s, d, t in res[:15]:
    print(f'  {s:10s} {d} {t:8.4f}:  all {tot:+.2f} | COCO {c:+.2f} | LVIS {l:+.2f}')
