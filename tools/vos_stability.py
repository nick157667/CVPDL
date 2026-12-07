"""Temporal stability / overlap statistics of DAVIS predictions (per-object mask dirs from
vos_insid3.py or label-map dirs from vos_fuse.py), on frames 1..T-1 of DAVIS 2017 val.
  - frame-to-frame IoU of each object's mask (ground truth for reference)
  - sudden jumps: transitions whose IoU is lower than the ground truth's by > 0.3
  - overlap: multi-object frames where > 5% of the predicted area is claimed by >= 2 objects
Usage: python tools/vos_stability.py DIR [DIR ...]
"""
import os, sys, numpy as np
from PIL import Image
ROOT = 'data_ref/DAVIS/DAVIS'


def iou(a, b):
    u = (a | b).sum(); return 1.0 if u == 0 else (a & b).sum() / u


def load(d, v, o, f):
    p = os.path.join(d, v, str(o), f + '.png')
    if os.path.exists(p):
        return np.array(Image.open(p)) > 127
    return np.array(Image.open(os.path.join(d, v, f + '.png'))) == o


for d in sys.argv[1:]:
    gt_tc, pr_tc, jumps, n, ovf, ov_frames, nf = [], [], 0, 0, [], 0, 0
    per = {}
    for v in sorted(open(f'{ROOT}/ImageSets/2017/val.txt').read().split()):
        frames = sorted(f[:-4] for f in os.listdir(f'{ROOT}/JPEGImages/480p/{v}'))[1:]
        G = [np.array(Image.open(f'{ROOT}/Annotations/480p/{v}/{f}.png')) for f in frames]
        objs = [int(o) for o in np.unique(np.array(Image.open(f'{ROOT}/Annotations/480p/{v}/00000.png'))) if o not in (0, 255)]
        P = {o: [load(d, v, o, f) for f in frames] for o in objs}
        vj = 0
        for o in objs:
            for t in range(1, len(frames)):
                pi, gi = iou(P[o][t - 1], P[o][t]), iou(G[t - 1] == o, G[t] == o)
                pr_tc.append(pi); gt_tc.append(gi); n += 1
                if pi < gi - 0.3:
                    jumps += 1; vj += 1
        if len(objs) > 1:
            for t in range(len(frames)):
                cnt = sum(P[o][t].astype(int) for o in objs)
                nf += 1
                if (cnt > 0).any():
                    r = (cnt > 1).sum() / (cnt > 0).sum(); ovf.append(r); ov_frames += r > 0.05
        per[v] = vj
    print(f'== {d}')
    print(f' frame-to-frame IoU  GT {np.mean(gt_tc):.3f}  pred {np.mean(pr_tc):.3f}')
    print(f' sudden jumps: {jumps}/{n} = {100 * jumps / n:.1f}%')
    print(f' overlap frames (>5%): {ov_frames}/{nf} = {100 * ov_frames / nf:.1f}%, mean overlap {100 * np.mean(ovf):.1f}%')
    print(' most jumps:', sorted(per.items(), key=lambda x: -x[1])[:6])
