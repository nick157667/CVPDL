"""[Ours, diagnostic] Is the FSVOS error driven by the support set or by the segmentation method?

Writes output/vid_cs/VERIFY.md with
  1. support resampling: pass-1 mask agreement (IoU, frames where either mask is non-empty)
       between methods  (tau_select vs cycle-semantic, same supports, seed 42)
       between supports (tau_select seed 42 vs 43 vs 44, same method)
     and the per-query |final J&F difference| for the same two comparisons, plus val J&F per seed
  2. number of supports: val J&F for 1 / 3 / 5 / 10 shots (tau_select, stab x back, propagation)
  3. oracle: 4 external supports + 1 frame of the query video itself (ground truth)
"""
import glob, json, os
import numpy as np

EVAL = (240, 424)
F = 'output/fsvos'; D = 'output/vid_cs/dump'; OUT = 'output/vid_cs/VERIFY.md'
FOLDS = (0, 1, 2)
unpack = lambda z: np.unpackbits(z['m'], axis=-1)[..., :EVAL[1]].astype(bool)


def ld(p):
    d = json.load(open(p)); return d[next(iter(d))]


def fold_jf(q):
    cls = {}
    for r in q.values():
        c = cls.setdefault(r['cls'], [0.0, 0.0, 0]); c[0] += r['J']; c[1] += r['F']; c[2] += r['n']
    J = np.mean([100 * v[0] / v[2] for v in cls.values()]); Fm = np.mean([100 * v[1] / v[2] for v in cls.values()])
    return (J + Fm) / 2


def jf_q(r):
    return 50 * (r['J'] + r['F']) / r['n']


lines = ['# 驗證：錯誤主要來自支援圖，還是分割方法？（MiniVSPW val，fold 0–2）', '']

# ---------- 1. support resampling ----------
def mask_iou(a, b):
    inter = (a & b).reshape(len(a), -1).sum(1); uni = (a | b).reshape(len(a), -1).sum(1)
    ok = uni > 0
    return inter[ok] / uni[ok]


pairs = {'方法不同（tau_select vs cycle-semantic，同一組支援圖）': ('val{f}_tsel', 'val{f}_cs'),
         '支援圖不同（tau_select，種子 42 vs 43）': ('val{f}_tsel', 'val{f}_tsel_s43'),
         '支援圖不同（tau_select，種子 42 vs 44）': ('val{f}_tsel', 'val{f}_tsel_s44'),
         '支援圖不同（tau_select，種子 43 vs 44）': ('val{f}_tsel_s43', 'val{f}_tsel_s44')}
lines += ['## 1. 換一組支援圖', '', '### 第一遍 mask 的一致程度（兩邊任一有切到東西的幀，IoU 平均）', '',
          '| 比較 | 所有幀 | 種子 42 的可信幀 |', '|---|---:|---:|']
for name, (x, y) in pairs.items():
    allv, trv = [], []
    for f in FOLDS:
        for fn in glob.glob(f'{F}/{x.format(f=f)}/masks/*.npz'):
            g = fn.replace(x.format(f=f), y.format(f=f))
            if not os.path.exists(g):
                continue
            za, zb = np.load(fn), np.load(g); ma, mb = unpack(za), unpack(zb)
            if len(ma) != len(mb):
                continue
            allv.append(mask_iou(ma, mb))
            z0 = np.load(fn.replace(x.format(f=f), f'val{f}_tsel'))
            m0 = unpack(z0); sc = z0['stab'] * z0['back']
            tr = [t for t in np.argsort(-sc) if m0[t].mean() >= 0.002][:5]
            if tr:
                trv.append(mask_iou(ma[tr], mb[tr]))
    a = 100 * np.concatenate(allv).mean() if allv else float('nan'); t = 100 * np.concatenate(trv).mean() if trv else float('nan')
    lines.append(f'| {name} | {a:.1f}% | {t:.1f}% |')

lines += ['', '### 最終結果（stab×back + 傳播）', '', '| 設定 | val0 | val1 | val2 | 平均 J&F |', '|---|---:|---:|---:|---:|']
runs = {'tau_select，種子 42（原本）': 'base_val{f}', 'tau_select，種子 43': 's43_val{f}', 'tau_select，種子 44': 's44_val{f}',
        'cycle-semantic，種子 42': 'cs_full_val{f}'}
res = {}
for name, pat in runs.items():
    try:
        res[name] = {f: ld(f'{D}/{pat.format(f=f)}.json') for f in FOLDS}
    except FileNotFoundError:
        continue
    v = [fold_jf(res[name][f]) for f in FOLDS]
    lines.append(f'| {name} | ' + ' | '.join(f'{x:.2f}' for x in v) + f' | {np.mean(v):.2f} |')

def mad(a, b):
    d = [abs(jf_q(res[a][f][k]) - jf_q(res[b][f][k])) for f in FOLDS for k in res[a][f] if k in res[b][f]]
    return np.mean(d), np.median(d), np.mean(np.array(d) > 10)

lines += ['', '### 每題最終 J&F 的變化幅度（|差|）', '', '| 比較 | 平均 | 中位數 | 差超過 10 分的題目比例 |', '|---|---:|---:|---:|']
base = 'tau_select，種子 42（原本）'
for other, lab in [('cycle-semantic，種子 42', '換方法'), ('tau_select，種子 43', '換支援圖（43）'), ('tau_select，種子 44', '換支援圖（44）')]:
    if base in res and other in res:
        m, md, p = mad(base, other)
        lines.append(f'| {lab} | {m:.1f} | {md:.1f} | {100 * p:.0f}% |')

# ---------- 2. shots ----------
lines += ['', '## 2. 支援圖數量（tau_select，stab×back + 傳播，種子 42）', '', '| 支援圖張數 | val0 | val1 | val2 | 平均 J&F |', '|---|---:|---:|---:|---:|']
for k, pat in [(1, 'shot1_val{f}'), (3, 'shot3_val{f}'), (5, 'base_val{f}'), (10, 'shot10_val{f}')]:
    try:
        v = [fold_jf(ld(f'{D}/{pat.format(f=f)}.json')) for f in FOLDS]
        lines.append(f'| {k} | ' + ' | '.join(f'{x:.2f}' for x in v) + f' | {np.mean(v):.2f} |')
    except FileNotFoundError:
        lines.append(f'| {k} | 缺 | | | |')
short = []
for f in FOLDS:
    cls = json.load(open(f'data_ref/VSPW_lists/nminivspw_pascal/class_val_{f}.json'))
    vids = {}
    for line in open(f'data_ref/VSPW_lists/nminivspw_pascal/val_{f}.txt'):
        vids.setdefault(line.split()[0], None)
    # count videos per class from the pass-1 results of the base run
    r = json.load(open(f'{F}/val{f}_tsel/results.json'))
    for c, nm in cls.items():
        n = sum(1 for v in r.values() if str(v['cls']) == c)
        if n - 1 < 10:
            short.append(f'{nm}（val{f}，其他影片 {n - 1} 部）')
lines += ['', '10 張時，其他影片不足 10 部的類別會重複抽到同一部影片：' + ('、'.join(sorted(set(short))) if short else '無'), '']

# ---------- 3. oracle ----------
lines += ['## 3. 作弊對照：5 張支援圖中換 1 張成查詢影片自己的一幀（附正確 mask）', '',
          '| 設定 | val0 | val1 | val2 | 平均 J&F |', '|---|---:|---:|---:|---:|']
for name, pat in [('5 張都來自其他影片（原本）', 'base_val{f}'), ('4 張其他影片 + 1 張同影片', 'oracle_val{f}')]:
    try:
        v = [fold_jf(ld(f'{D}/{pat.format(f=f)}.json')) for f in FOLDS]
        lines.append(f'| {name} | ' + ' | '.join(f'{x:.2f}' for x in v) + f' | {np.mean(v):.2f} |')
    except FileNotFoundError:
        lines.append(f'| {name} | 缺 | | | |')
lines += ['', '注意：同影片那一幀本身也在評分範圍內（每部影片 33–136 幀中的 1 幀），會讓分數略為偏高。', '']
open(OUT, 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
