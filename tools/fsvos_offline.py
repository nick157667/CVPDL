"""Offline post-processing study on saved per-frame FSVOS masks (tools/fsvos_minivspw.py output).
Usage: python tools/fsvos_offline.py output/fsvos/val0_ssgate [more dirs]
"""
import json, sys, glob, os
sys.path.insert(0, '.')
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter1d
from tools.davis_metrics import db_eval_iou, db_eval_boundary
EVAL = (240, 424); ROOT = 'data_ref/VSPW_480p/data'

def load(d):
    out = []
    for f in sorted(glob.glob(f'{d}/masks/*.npz')):
        z = np.load(f); c, q = os.path.basename(f)[:-4].split('_', 1)
        m = np.unpackbits(z['m'], axis=-1)[..., :EVAL[1]].astype(bool)
        g = np.stack([np.array(Image.open(f'{ROOT}/{q}/mask/{fr[:-4]}.png').resize(EVAL[::-1], Image.NEAREST)) == int(c) for fr in z['frames']])
        out.append((int(c), q, m, g))
    return out

def score(data, fn):
    by = {}
    for c, q, m, g in data:
        p = fn(m)
        a = by.setdefault(c, [0, 0, 0])
        a[0] += sum(db_eval_iou(g[t], p[t]) for t in range(len(g)))
        a[1] += sum(db_eval_boundary(g[t], p[t]) for t in range(len(g))); a[2] += len(g)
    J = np.mean([100 * a[0] / a[2] for a in by.values()]); F = np.mean([100 * a[1] / a[2] for a in by.values()])
    return J, F

def vote(k):
    return lambda m: uniform_filter1d(m.astype(np.float32), size=k, axis=0, mode='nearest') > 0.5

def main():
  for d in sys.argv[1:]:
      data = load(d)
      # diagnostics
      empty = sum((g.sum((1, 2)) == 0).sum() for _, _, _, g in data); tot = sum(len(g) for *_, g in data)
      fp_empty = sum(((g.sum((1, 2)) == 0) & (m.sum((1, 2)) > 0)).sum() for _, _, m, g in data)
      print(f'{d}: {tot} frames, {empty} without the class ({fp_empty} of them with a false positive)')
      for name, fn in [('per-frame', lambda m: m)] + [(f'temporal vote k={k}', vote(k)) for k in (3, 5, 9, 15)] + \
                      [('video-level OR (upper-ish)', lambda m: np.repeat(m.any(0, keepdims=True), len(m), 0))]:
          J, F = score(data, fn); print(f'  {name:28s} J {J:5.1f} F {F:5.1f} J&F {(J + F) / 2:5.1f}')


if __name__ == '__main__':
    main()
