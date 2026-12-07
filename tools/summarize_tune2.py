"""Summarise the t2-* tuning runs (COCO-20i / LVIS training splits, official images)."""
import glob, json, re
from collections import defaultdict
r = defaultdict(dict)
for f in glob.glob('output/exp/t2-*/result.json'):
    j = json.load(open(f)); m = re.match(r't2-(.+)-(coco|lvis)trn(\d)$', j['args']['exp_name'])
    if m: r[m.group(1)][f'{m.group(2)}{m.group(3)}'] = j['miou']
cols = ['coco0', 'coco1', 'lvis0', 'lvis1']
print('| config | ' + ' | '.join(cols) + ' | COCO avg | LVIS avg | all avg |')
print('|---|' + '---|' * (len(cols) + 3))
base = r.get('base', {})
for c in sorted(r, key=lambda k: (k != 'base', k)):
    v = r[c]
    cells = [f"{v[k]:.1f}" if k in v else '–' for k in cols]
    def avg(ks): return sum(v[k] for k in ks) / len(ks) if all(k in v for k in ks) else None
    a = [avg(['coco0', 'coco1']), avg(['lvis0', 'lvis1']), avg(cols)]
    b = [None if not base else (sum(base[k] for k in ks) / len(ks) if all(k in base for k in ks) else None)
         for ks in (['coco0', 'coco1'], ['lvis0', 'lvis1'], cols)]
    cells += ['–' if x is None else (f'{x:.1f}' + ('' if c == 'base' or y is None else f' ({x - y:+.1f})')) for x, y in zip(a, b)]
    print(f'| {c} | ' + ' | '.join(cells) + ' |')
