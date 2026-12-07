"""Collect output/exp/*/result.json into a markdown table (fold-averaged).

Experiment names look like <config>-<dataset>-f<fold> or <config>-<dataset>;
runs sharing <config>-<dataset> are averaged over folds.
Usage: python tools/summarize.py [output/exp] > results.md
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

root = sys.argv[1] if len(sys.argv) > 1 else 'output/exp'
groups = defaultdict(dict)
for f in sorted(glob.glob(os.path.join(root, '*', 'result.json'))):
    r = json.load(open(f))
    name = r['args']['exp_name']
    m = re.match(r'(.*?)-?(f|trn)(\d)$', name)
    key, fold = (m.group(1), m.group(2) + m.group(3)) if m else (name, '-')
    groups[key][fold] = r['miou']

print('| experiment | folds | mean mIoU |')
print('|---|---|---|')
for key in sorted(groups):
    folds = groups[key]
    per = ' / '.join(f'{folds[k]:.1f}' for k in sorted(folds))
    mean = sum(folds.values()) / len(folds)
    print(f'| {key} | {per} | **{mean:.1f}** |')
