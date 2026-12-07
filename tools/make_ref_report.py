"""Final paper-setting comparison (authors' env: py3.10 / torch 2.7.1+cu126,
official images, CRF, full episodes, seed 0).

  original = untouched official repo   (../insid3_official/output/exp/ref-orig-*.log)
  ours     = + Self-support (beta 0.5) (output/exp/ref-ss-*.log)

Writes outputs/report/ref_results.md and ref_delta.png.
Usage (from insid3/): python tools/make_ref_report.py
"""
import glob
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PAPER = {'coco': 57.6, 'lvis': 41.8, 'pascal': 50.5, 'paco': 38.7, 'isic': 54.4,
         'suim': 54.9, 'isaid': 52.1, 'lung': 78.8}
NAMES = [('coco', 'COCO-20i', 4), ('lvis', 'LVIS-92i', 10), ('pascal', 'PASCAL-Part', 4),
         ('paco', 'PACO-Part', 4), ('isic', 'ISIC', 1), ('suim', 'SUIM', 1),
         ('isaid', 'iSAID', 3), ('lung', 'Chest X-ray', 1)]


def read(pattern):
    out = {}
    for f in glob.glob(pattern):
        m = re.search(r'ref-\w+-(\w+?)(?:-f(\d))?\.log$', f)
        txt = open(f).read()
        v = re.findall(r'^mIoU = ([\d.]+)', txt, re.M)
        if m and v:
            out.setdefault(m.group(1), {})[int(m.group(2) or 0)] = float(v[-1])
    return out


orig = read('../insid3_official/output/exp/ref-orig-*.log')
ours = read('output/exp/ref-ss-*.log')
ssa = read('output/exp/ref-ssgate-*.log')   # + leak gate (ref_drop <= 0.10)

rows, deltas, avg = [], [], {'paper': [], 'orig': [], 'ours': []}
for key, name, nf in NAMES:
    o, s, a = orig.get(key, {}), ours.get(key, {}), ssa.get(key, {})
    if len(o) < nf or len(s) < nf:
        rows.append(f'| {name} | {PAPER[key]:.1f} | ({len(o)}/{nf} folds) | ({len(s)}/{nf} folds) | – | – |')
        continue
    mo, ms = sum(o.values()) / nf, sum(s.values()) / nf
    if len(a) == nf:
        ma = sum(a.values()) / nf; acell = f'{ma:.1f} ({ma - mo:+.1f})'; avg.setdefault('ssa', []).append(ma)
    else:
        acell = f'({len(a)}/{nf} folds)'
    rows.append(f'| {name} | {PAPER[key]:.1f} | {mo:.1f} | **{ms:.1f}** | {ms - mo:+.1f} | {acell} |')
    deltas.append((name, (ma if len(a) == nf else ms) - mo))
    avg['paper'].append(PAPER[key]); avg['orig'].append(mo); avg['ours'].append(ms)

md = ['| Dataset | ① Paper | ② Original, rerun | ③ Ours (+ Self-support) | ③ − ② | ④ + leak gate (Δ vs ②) |',
      '|---|---|---|---|---|---|'] + rows
n = len(avg['orig'])
if n:
    m = {k: sum(v) / len(v) for k, v in avg.items() if v}
    acell = f"{m['ssa']:.1f} ({m['ssa'] - m['orig']:+.1f})" if len(avg.get('ssa', [])) == n else ''
    md.append(f"| **Average ({n} datasets)** | {m['paper']:.1f} | {m['orig']:.1f} | **{m['ours']:.1f}** | "
              f"{m['ours'] - m['orig']:+.1f} | {acell} |")
os.makedirs('outputs/report', exist_ok=True)
open('outputs/report/ref_results.md', 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))

if deltas:
    BLUE, RED, GRAY = '#257de0', '#ec4647', '#8a8a8a'
    fig, ax = plt.subplots(figsize=(8, 3.8))
    names = [d[0] for d in deltas]; vals = [d[1] for d in deltas]
    ax.bar(names, vals, 0.6, color=[BLUE if v >= 0 else RED for v in vals])
    for i, v in enumerate(vals):
        ax.text(i, v + (0.12 if v >= 0 else -0.12), f'{(0.0 if abs(v) < 0.05 else v):+.1f}',
                ha='center', va='bottom' if v >= 0 else 'top', fontsize=9, color='#191919')
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_ylim(min(vals + [0]) - 0.8, max(vals) + 0.8)
    ax.set_ylabel('Δ mIoU vs. original INSID3')
    ax.set_title("Self-Support + leak gate vs. original INSID3 (authors' env., official data, CRF, full episodes)",
                 loc='left', fontsize=10)
    for s_ in ('top', 'right'):
        ax.spines[s_].set_visible(False)
    ax.grid(axis='y', color='#e6e6e6', lw=0.8); ax.set_axisbelow(True)
    plt.xticks(fontsize=9); plt.tight_layout()
    plt.savefig('outputs/report/ref_delta.png', dpi=150)
    print('saved outputs/report/ref_delta.png')
