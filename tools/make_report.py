"""Aggregate output/exp/*/result.json into the final tables + figures.

Writes outputs/report/results.json, results.md and delta_per_dataset.png.
Usage: python tools/make_report.py
"""
import glob
import json
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'outputs/report'
os.makedirs(OUT, exist_ok=True)

runs = defaultdict(dict)  # (config, dataset) -> {fold: miou}
for f in glob.glob('output/exp/*/result.json'):
    r = json.load(open(f))
    m = re.match(r'(.+)-(coco|pascal|suim|lvis|paco|isaid)(?:-f(\d))?$', r['args']['exp_name'])
    if not m:
        continue
    cfg, ds, fold = m.group(1), m.group(2), int(m.group(3) or 0)
    if cfg == 'scipy':
        cfg = 'base'   # scipy clustering == original partition (verified)
    runs[(cfg, ds)][fold] = r['miou']

DATASETS = [('coco', 'COCO-20i', 4), ('lvis', 'LVIS-92i', 10), ('pascal', 'PASCAL-Part', 4),
            ('paco', 'PACO-Part', 4), ('suim', 'SUIM', 1), ('isaid', 'iSAID', 3)]
CONFIGS = [('base', 'Original INSID3'), ('ss', '+ Self-support (ours)'),
           ('ssg', '+ Self-support + leak guard (ablation)'),
           ('pooled', 'Pooled clustering (fast)'), ('pooledss', 'Pooled + Self-support (fast, ours)'),
           ('basecrf', 'Original + CRF (paper setting)'), ('sscrf', '+ Self-support + CRF (ours)')]


def mean(cfg, ds, nfold):
    d = runs.get((cfg, ds), {})
    if len(d) < nfold:
        return None, len(d)
    return sum(d.values()) / len(d), len(d)


table = {}
lines = ['| Method | ' + ' | '.join(n for _, n, _ in DATASETS) + ' |',
         '|---|' + '---|' * len(DATASETS)]
for cfg, cname in CONFIGS:
    row = []
    for ds, _, nf in DATASETS:
        v, n = mean(cfg, ds, nf)
        table[f'{cfg}/{ds}'] = v
        if v is None:
            row.append('–' if n == 0 else f'({n}/{nf} folds)')
        else:
            b, _ = mean('base' if 'crf' not in cfg else 'basecrf', ds, nf)
            delta = '' if cfg in ('base', 'basecrf') or b is None else f' ({v - b:+.1f})'
            row.append(f'{v:.1f}{delta}')
    lines.append(f'| {cname} | ' + ' | '.join(row) + ' |')
md = '\n'.join(lines)
open(f'{OUT}/results.md', 'w').write(md + '\n')
json.dump({'per_fold': {f'{c}/{d}': v for (c, d), v in runs.items()}, 'means': table},
          open(f'{OUT}/results.json', 'w'), indent=1)
print(md)

# ── Figure: mIoU change vs. original, per dataset ──────────────────────────
GRAY, BLUE, ORANGE = '#8a8a8a', '#257de0', '#f47230'
names, d_ss, d_fast = [], [], []
for ds, name, nf in DATASETS:
    b, _ = mean('base', ds, nf)
    s, _ = mean('ss', ds, nf)
    p, _ = mean('pooledss', ds, nf)
    if b is None or s is None:
        continue
    names.append(name); d_ss.append(s - b); d_fast.append(None if p is None else p - b)
if names:
    fig, ax = plt.subplots(figsize=(8, 4.0))
    x = range(len(names)); w = 0.36
    ax.bar([i - w / 2 - 0.01 for i in x], d_ss, w, color=BLUE, label='+ Self-support (ours)')
    ax.bar([i + w / 2 + 0.01 for i in x], [v or 0 for v in d_fast], w, color=ORANGE,
           label='Pooled + Self-support (2.5× faster)')
    for i, (a, b) in enumerate(zip(d_ss, d_fast)):
        ax.text(i - w / 2, a + (0.15 if a >= 0 else -0.15), f'{(0.0 if abs(a) < 0.05 else a):+.1f}', ha='center',
                va='bottom' if a >= 0 else 'top', fontsize=8, color='#191919')
        if b is not None:
            ax.text(i + w / 2, b + (0.15 if b >= 0 else -0.15), f'{b:+.1f}', ha='center',
                    va='bottom' if b >= 0 else 'top', fontsize=8, color='#191919')
    lo = min(d_ss + [v for v in d_fast if v is not None]); hi = max(d_ss + [v for v in d_fast if v is not None])
    ax.set_ylim(min(lo, 0) - 0.7, hi + 0.6)
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_xticks(list(x)); ax.set_xticklabels(names)
    ax.set_ylabel('Δ mIoU vs. original INSID3')
    ax.set_title('Change in mIoU per benchmark (1-shot, no CRF)', loc='left', fontsize=11, pad=22)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(axis='y', color='#e6e6e6', lw=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2)
    plt.tight_layout(); plt.savefig(f'{OUT}/delta_per_dataset.png', dpi=150)
    print('saved', f'{OUT}/delta_per_dataset.png')


# ── Extra tables: 5-shot, ViT-B, train-split ablations, speed ─────────────
def folds(prefix):
    out = {}
    for f in glob.glob(f'output/exp/{prefix}_*/result.json'):
        r = json.load(open(f)); out[r['args']['exp_name']] = r
    return out

def fold_mean(names):
    rs = folds('*')
    vals = [rs[n]['miou'] for n in names if n in rs]
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)

extra = []
b5, n5 = fold_mean([f'k5-mean-vote-f{f}' for f in range(4)])
s5, m5 = fold_mean([f'k5ss-vote-f{f}' for f in range(4)])
if b5 and s5:
    extra += ['', '### 5-shot COCO-20i', '| Method | mIoU |', '|---|---|',
              f'| Original INSID3 ({n5} folds) | {b5:.1f} |', f'| + Self-support ({m5} folds) | {s5:.1f} ({s5 - b5:+.1f}) |']
bb, nb = fold_mean([f'vitb-base-coco-f{f}' for f in range(4)])
sb, mb = fold_mean([f'vitb-ss-coco-f{f}' for f in range(4)])
if bb and sb:
    extra += ['', '### Backbone generalisation (DINOv3 ViT-B, COCO-20i, beta tuned on ViT-L)', '| Method | mIoU |', '|---|---|',
              f'| Original INSID3 ({nb} folds) | {bb:.1f} |', f'| + Self-support ({mb} folds) | {sb:.1f} ({sb - bb:+.1f}) |']

tune = defaultdict(dict)
for name, r in folds('tune-*').items():
    m = re.match(r'tune-(.+)-trn(\d)$', name)
    if m: tune[m.group(1)][int(m.group(2))] = r['miou']
if tune:
    extra += ['', '### Ablations on the COCO-20i *training* split (500 episodes per fold, folds trn0/trn1)',
              '| Variant | trn0 | trn1 | mean |', '|---|---|---|---|']
    for k in sorted(tune):
        v = tune[k]
        if len(v) == 2:
            extra.append(f'| {k} | {v[0]:.1f} | {v[1]:.1f} | {(v[0] + v[1]) / 2:.1f} |')

bench = folds('bench-*')
if bench:
    extra += ['', '### Speed (RTX 4090, COCO-20i fold 0, 200 episodes, 1024 px, idle GPU)',
              '| Config | mIoU (200 ep.) | ms / episode | clustering ms |', '|---|---|---|---|']
    for n in ['bench-orig', 'bench-scipy', 'bench-scipy-ss', 'bench-pooled', 'bench-pooled-ss',
              'bench-orig-crf', 'bench-scipy-ss-crf']:
        if n in bench:
            r = bench[n]
            extra.append(f"| {n[6:]} | {r['miou']:.1f} | {r['latency_ms']:.0f} | {r['stages_ms'].get('clustering', float('nan')):.0f} |")

if extra:
    with open(f'{OUT}/results.md', 'a') as fp:
        fp.write('\n'.join(extra) + '\n')
    print('\n'.join(extra))


# ── Seed robustness on COCO-20i (seed 0 = main runs) ──────────────────────
import statistics
allr = folds('*')
rows = []
for sd in (0, 1, 2):
    if sd == 0:
        bn = [f'scipy-coco-f{f}' for f in range(4)]; sn = [f'ss-coco-f{f}' for f in range(4)]
    else:
        bn = [f'seed{sd}-base-coco-f{f}' for f in range(4)]; sn = [f'seed{sd}-ss-coco-f{f}' for f in range(4)]
    if all(n in allr for n in bn + sn):
        b = sum(allr[n]['miou'] for n in bn) / 4; s_ = sum(allr[n]['miou'] for n in sn) / 4
        rows.append((sd, b, s_))
if rows:
    seed_md = ['', '### Seed robustness (COCO-20i, 4 folds x 1000 episodes per seed)',
               '| seed | Original | + Self-support | gain |', '|---|---|---|---|']
    for sd, b, s_ in rows:
        seed_md.append(f'| {sd} | {b:.1f} | {s_:.1f} | {s_ - b:+.1f} |')
    if len(rows) > 1:
        g = [s_ - b for _, b, s_ in rows]
        seed_md.append(f'| mean ± std | {statistics.mean(r[1] for r in rows):.1f} ± {statistics.stdev(r[1] for r in rows):.1f} '
                       f'| {statistics.mean(r[2] for r in rows):.1f} ± {statistics.stdev(r[2] for r in rows):.1f} '
                       f'| {statistics.mean(g):+.1f} ± {statistics.stdev(g):.1f} |')
    with open(f'{OUT}/results.md', 'a') as fp:
        fp.write('\n'.join(seed_md) + '\n')
    print('\n'.join(seed_md))
