"""Qualitative comparison: original INSID3 vs. + self-support (ours).

Samples N episodes, runs both models, then plots the 4 largest improvements,
the largest degradation and one random episode (to stay honest).
Columns: reference+mask | target+GT | original (IoU) | ours (IoU)

Usage: python tools/qualitative_ss.py <dataset> <fold> <n_sample> <out.png> [beta]
"""
import sys, random
sys.path.insert(0, '.')
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from datasets import build_dataset
from models import _build_encoder
from models.insid3 import INSID3


def overlay(img, mask, color):
    img = np.asarray(img).astype(np.float32) / 255
    m = mask.astype(bool)
    out = img.copy()
    out[m] = 0.45 * img[m] + 0.55 * np.array(color)
    return out


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return 100.0 * np.logical_and(a, b).sum() / u if u else 100.0


def main(dataset, fold, n, out, beta=0.5):
    np.random.seed(1); random.seed(1); torch.manual_seed(1)
    ds = build_dataset(dataset, SimpleNamespace(data_root='data', fold=fold, shots=1, coco_split='val'))
    enc = _build_encoder('large').cuda().eval()
    kw = dict(encoder=enc, resize_to_orig_size=True, fast_ops=True, cluster_method='scipy')
    models = {'original INSID3': INSID3(**kw), f'+ self-support (ours)': INSID3(self_support=beta, **kw)}
    rows = []
    for i in range(n):
        b = ds[i]
        gt = b['tgt_mask'].numpy() > 0.5
        preds = {}
        for name, m in models.items():
            m.set_reference(b['ref_imgs'][0], b['ref_masks'][0])
            m.set_target(b['tgt_img'])
            p = m.segment().float()
            preds[name] = np.array(F.interpolate(p[None, None].cpu(), size=gt.shape)[0, 0] > 0.5)
        ious = [iou(preds[k], gt) for k in models]
        rows.append((ious[1] - ious[0], b, gt, preds, ious))
    order = sorted(range(len(rows)), key=lambda k: rows[k][0])
    pick = order[::-1][:4] + [order[0]] + [random.choice(order[4:-1])]
    labels = ['improved'] * 4 + ['worst case'] + ['random']
    fig, axes = plt.subplots(len(pick), 4, figsize=(16, 3.6 * len(pick)))
    for r, (k, lab) in enumerate(zip(pick, labels)):
        _, b, gt, preds, ious = rows[k]
        ax = axes[r]
        ax[0].imshow(overlay(b['ref_imgs'][0], b['ref_masks'][0].numpy() > 0.5, (1, .2, .2)))
        ax[0].set_title(f'[{lab}] reference + mask')
        ax[1].imshow(overlay(b['tgt_img'], gt, (.2, .4, 1))); ax[1].set_title('target + GT')
        for j, name in enumerate(models):
            ax[2 + j].imshow(overlay(b['tgt_img'], preds[name], (.1, .8, .2)))
            ax[2 + j].set_title(f'{name}: IoU {ious[j]:.1f}')
        for a in ax:
            a.axis('off')
    plt.tight_layout()
    plt.savefig(out, dpi=65)
    d = np.array([r[0] for r in rows])
    print(f'saved {out}; over {n} episodes: improved {np.mean(d > 1)*100:.0f}%, '
          f'worse {np.mean(d < -1)*100:.0f}%, mean dIoU {d.mean():+.1f}')


if __name__ == '__main__':
    a = sys.argv
    main(a[1], int(a[2]), int(a[3]), a[4], float(a[5]) if len(a) > 5 else 0.5)
