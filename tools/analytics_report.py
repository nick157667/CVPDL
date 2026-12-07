"""Turn tools/analytics_data.py output into markdown tables (printed to stdout).
Usage: python tools/analytics_report.py outputs/analysis/analytics.json
"""
import json, sys
from collections import defaultdict

rows = json.load(open(sys.argv[1]))
NAME = {'coco': 'COCO-20i', 'lvis': 'LVIS-92i', 'pascal_part': 'PASCAL-Part', 'paco_part': 'PACO-Part',
        'suim': 'SUIM', 'isaid': 'iSAID', 'isic': 'ISIC', 'lung': 'Chest X-ray'}
ORDER = ['coco', 'lvis', 'pascal_part', 'paco_part', 'suim', 'isaid', 'isic', 'lung']
for r in rows:
    for t in 'osg':
        r[f'iou_{t}'] = 100 * r[f'i_{t}'] / r[f'u_{t}'] if r[f'u_{t}'] else 100.0
by_ds = defaultdict(list)
for r in rows:
    by_ds[r['ds']].append(r)


def miou(rs, pick):
    """class-aggregated mIoU per (ds, fold), averaged over folds; pick(r) -> 'o'|'s'|'g'"""
    folds = defaultdict(list)
    for r in rs:
        folds[r['fold']].append(r)
    vals = []
    for fr in folds.values():
        I, U = defaultdict(float), defaultdict(float)
        for r in fr:
            t = pick(r); I[r['cls']] += r[f'i_{t}']; U[r['cls']] += r[f'u_{t}']
        vals.append(100 * sum(I[c] / U[c] for c in U if U[c] > 0) / len(U))
    return sum(vals) / len(vals)


def pct(n, d):
    return f'{100 * n / d:.0f}%' if d else '–'


print('## T1 mIoU on the sampled test episodes (no CRF)\n')
print('| 資料集 | episodes | 原版 | 只用 SS | 最終方法 | 上限（每個 episode 挑 原版/SS 較好者） | 最終方法距上限 |')
print('|---|---|---|---|---|---|---|')
for d in ORDER:
    rs = by_ds[d]
    o, s, g = (miou(rs, lambda r, t=t: t) for t in 'osg')
    orc = miou(rs, lambda r: 's' if r['iou_s'] > r['iou_o'] else 'o')
    print(f'| {NAME[d]} | {len(rs)} | {o:.1f} | {s:.1f} ({s - o:+.1f}) | **{g:.1f} ({g - o:+.1f})** | {orc:.1f} ({orc - o:+.1f}) | {orc - g:.1f} |')

print('\n## T2 IoU distribution of the FINAL method (share of episodes)\n')
print('| 資料集 | IoU < 10（完全失敗） | 10–50（部分） | 50–80 | ≥ 80（良好） | 原版 IoU < 10 |')
print('|---|---|---|---|---|---|')
for d in ORDER:
    rs = by_ds[d]; n = len(rs)
    b = [sum(lo <= r['iou_g'] < hi for r in rs) for lo, hi in ((0, 10), (10, 50), (50, 80), (80, 101))]
    print(f'| {NAME[d]} | **{pct(b[0], n)}** | {pct(b[1], n)} | {pct(b[2], n)} | {pct(b[3], n)} | {pct(sum(r["iou_o"] < 10 for r in rs), n)} |')

print('\n## T3 By object size (GT area / image): mean IoU, original -> final\n')
bins = [('小 (<1%)', 0, 0.01), ('中 (1–10%)', 0.01, 0.10), ('大 (≥10%)', 0.10, 2)]
print('| 資料集 | ' + ' | '.join(f'{b[0]}' for b in bins) + ' |')
print('|---|' + '---|' * len(bins))
for d in ORDER:
    cells = []
    for _, lo, hi in bins:
        rs = [r for r in by_ds[d] if lo <= r['gt_area'] < hi]
        if not rs:
            cells.append('–'); continue
        o = sum(r['iou_o'] for r in rs) / len(rs); g = sum(r['iou_g'] for r in rs) / len(rs)
        cells.append(f'{o:.0f} → {g:.0f} ({g - o:+.1f}), n={len(rs)}')
    print(f'| {NAME[d]} | ' + ' | '.join(cells) + ' |')
allr = [r for r in rows]
print('\n全部資料合併：')
for name, lo, hi in bins:
    rs = [r for r in allr if lo <= r['gt_area'] < hi]
    o = sum(r['iou_o'] for r in rs) / len(rs); g = sum(r['iou_g'] for r in rs) / len(rs)
    fail = sum(r['iou_g'] < 10 for r in rs)
    print(f'- {name}: n={len(rs)}, 原版 {o:.1f} → 最終 {g:.1f}；最終方法完全失敗（IoU<10）比例 {pct(fail, len(rs))}')

print('\n## T4 Leak gate behaviour\n')
print('| 資料集 | SS 有改變結果 | 閘門觸發 | 擋對（SS 較差） | 擋錯（SS 其實較好） | 漏掉的洩漏（未觸發但 SS 差 >5） |')
print('|---|---|---|---|---|---|')
tot = defaultdict(int)
for d in ORDER:
    rs = by_ds[d]
    changed = [r for r in rs if abs(r['iou_s'] - r['iou_o']) > 1e-6]
    fired = [r for r in rs if r['gate_fired']]
    right = [r for r in fired if r['iou_s'] < r['iou_o'] - 1]
    wrong = [r for r in fired if r['iou_s'] > r['iou_o'] + 1]
    missed = [r for r in rs if not r['gate_fired'] and r['iou_s'] < r['iou_o'] - 5]
    for k, v in (('n', len(rs)), ('changed', len(changed)), ('fired', len(fired)), ('right', len(right)), ('wrong', len(wrong)), ('missed', len(missed))):
        tot[k] += v
    print(f'| {NAME[d]} | {pct(len(changed), len(rs))} | {len(fired)} | {len(right)} | {len(wrong)} | {len(missed)} |')
print(f"| **合計** | {pct(tot['changed'], tot['n'])} | {tot['fired']} | {tot['right']} | {tot['wrong']} | {tot['missed']} |")

print('\n## T5 Why the FINAL method still fails completely (IoU < 10)\n')
print('| 資料集 | 失敗數 | 沒有候選區 | 候選區不在目標上 | 種子選錯 | 種子對但結果仍錯 | 其中：預測太大（>3× GT） | 其中：預測太小（<1/3 GT） |')
print('|---|---|---|---|---|---|---|---|')
T = defaultdict(int)
for d in ORDER:
    f = [r for r in by_ds[d] if r['iou_g'] < 10]
    c = defaultdict(int)
    for r in f:
        if not r.get('cand_any', True):
            c['nocand'] += 1
        elif not r.get('cand_on_gt', True):
            c['candoff'] += 1
        elif not r.get('seed_on_gt', True):
            c['seed'] += 1
        else:
            c['later'] += 1
            if r['area_g'] > 3 * max(r['gt_area'], 1e-6): c['big'] += 1
            elif r['area_g'] < r['gt_area'] / 3: c['small'] += 1
    for k in ('nocand', 'candoff', 'seed', 'later', 'big', 'small'):
        T[k] += c[k]
    T['n'] += len(f)
    print(f"| {NAME[d]} | {len(f)} | {c['nocand']} | {c['candoff']} | {c['seed']} | {c['later']} | {c['big']} | {c['small']} |")
print(f"| **合計** | {T['n']} | {T['nocand']} | {T['candoff']} | {T['seed']} | {T['later']} | {T['big']} | {T['small']} |")
fails = [r for r in rows if r['iou_g'] < 10]
if fails:
    ga = sorted(r['gt_area'] for r in fails)
    print(f"\n完全失敗的 episode：目標面積中位數 {100 * ga[len(ga) // 2]:.2f}% of image；"
          f"其中原版也失敗的比例 {pct(sum(r['iou_o'] < 10 for r in fails), len(fails))}")
