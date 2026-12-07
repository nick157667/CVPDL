"""Qualitative comparison under the final (paper-setting) conditions:
original INSID3 vs. + Self-Support, same encoder, same episodes, CRF on.

For every (dataset, fold) in JOBS it runs the first N test episodes (seed 0,
i.e. exactly the episodes used for the reported numbers), stores per-episode
IoU for both methods plus the images, and then writes
  outputs/report/qual/improved_<tag>.png   largest gains of that dataset
  outputs/report/qual/worse_<tag>.png      largest drops of that dataset
  outputs/report/qual/stats.json           per-dataset improved / worse ratios
  outputs/report/qual/best_improved.png    best gains across all datasets
  outputs/report/qual/clear_worse.png      clearest drops across all datasets

Usage (from insid3/, env insid3-ref): python tools/qual_compare.py [N]
"""
import json
import os
import random
import sys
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

N = int(sys.argv[1]) if len(sys.argv) > 1 else 80
OUT = 'outputs/report/qual'
JOBS = [  # (dataset, fold, tag, display name)
    ('coco', 0, 'coco_f0', 'COCO-20i'),
    ('coco', 2, 'coco_f2', 'COCO-20i'),
    ('lvis', 0, 'lvis_f0', 'LVIS-92i'),
    ('pascal_part', 1, 'pascal_f1', 'PASCAL-Part'),
    ('paco_part', 2, 'paco_f2', 'PACO-Part'),
    ('suim', 0, 'suim', 'SUIM'),
    ('isaid', 1, 'isaid_f1', 'iSAID'),
    ('isic', 0, 'isic', 'ISIC'),
]
RED, BLUE, GREEN, ORANGE = (0.93, 0.27, 0.28), (0.15, 0.49, 0.88), (0.0, 0.72, 0.58), (0.96, 0.45, 0.19)


def overlay(img, mask, color, alpha=0.5):
    img = np.asarray(img.convert('RGB')).astype(np.float32) / 255
    m = mask.astype(bool)
    if m.shape != img.shape[:2]:   # some datasets store masks at a different resolution
        m = F.interpolate(torch.tensor(m)[None, None].float(), size=img.shape[:2], mode='nearest')[0, 0].numpy() > 0.5
    out = img.copy()
    out[m] = (1 - alpha) * img[m] + alpha * np.array(color)
    return out


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return 100.0 * np.logical_and(a, b).sum() / u if u else 100.0


def to_np(mask, shape):
    m = mask.float()[None, None].cpu()
    return (F.interpolate(m, size=shape, mode='nearest')[0, 0] > 0.5).numpy()


def draw(rows, path, title):
    fig, axes = plt.subplots(len(rows), 5, figsize=(21, 3.9 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, e in enumerate(rows):
        ax = axes[r]
        ax[0].imshow(overlay(e['ref'], e['ref_mask'], RED)); ax[0].set_title(f"[{e['name']}] reference + mask", fontsize=10)
        ax[1].imshow(overlay(e['tgt'], e['gt'], BLUE)); ax[1].set_title('target + ground truth', fontsize=10)
        ax[2].imshow(overlay(e['tgt'], e['p_orig'], ORANGE)); ax[2].set_title(f"original INSID3   IoU {e['iou_orig']:.1f}", fontsize=10)
        d1, d2 = e['iou_ss'] - e['iou_orig'], e['iou_gate'] - e['iou_orig']
        ax[3].imshow(overlay(e['tgt'], e['p_ss'], GREEN)); ax[3].set_title(f"Self-Support only   IoU {e['iou_ss']:.1f} ({d1:+.1f})", fontsize=10)
        ax[4].imshow(overlay(e['tgt'], e['p_gate'], GREEN)); ax[4].set_title(f"+ leak gate (final)   IoU {e['iou_gate']:.1f} ({d2:+.1f})", fontsize=10, fontweight='bold')
        for a in ax:
            a.axis('off')
    fig.suptitle(title, fontsize=13, x=0.01, ha='left')
    plt.tight_layout(rect=(0, 0, 1, 0.985))
    plt.savefig(path, dpi=55)
    plt.close(fig)


def pick(cands, key, n=6, per_ds=2):
    out = []
    for e in cands:
        if key(e) and sum(p['name'] == e['name'] for p in out) < per_ds:
            out.append(e)
        if len(out) == n:
            break
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    enc = _build_encoder('large').cuda().eval()
    kw = dict(encoder=enc, resize_to_orig_size=True, mask_refiner='crf', fast_ops=True, cluster_method='scipy')
    m_orig, m_ss = INSID3(**kw), INSID3(self_support=0.5, **kw)
    m_gate = INSID3(self_support=0.5, ss_max_ref_drop=0.10, **kw)
    stats, pool = {}, []
    for ds_name, fold, tag, name in JOBS:
        np.random.seed(0); random.seed(0); torch.manual_seed(0)
        ds = build_dataset(ds_name, SimpleNamespace(data_root='data_ref', fold=fold, shots=1, coco_split='val'))
        eps = []
        for i in range(min(N, len(ds))):
            b = ds[i]
            gt = b['tgt_mask'].numpy() > 0.5
            preds = []
            for m in (m_orig, m_ss, m_gate):
                m.set_reference(b['ref_imgs'][0], b['ref_masks'][0]); m.set_target(b['tgt_img'])
                preds.append(to_np(m.segment(), gt.shape))
            eps.append(dict(name=name, tag=tag, ref=b['ref_imgs'][0], ref_mask=b['ref_masks'][0].numpy() > 0.5,
                            tgt=b['tgt_img'], gt=gt, p_orig=preds[0], p_ss=preds[1], p_gate=preds[2],
                            iou_orig=iou(preds[0], gt), iou_ss=iou(preds[1], gt), iou_gate=iou(preds[2], gt)))
        st = dict(dataset=name, fold=fold, episodes=len(eps))
        for v in ('ss', 'gate'):
            d = np.array([e[f'iou_{v}'] - e['iou_orig'] for e in eps])
            st[v] = dict(improved_pct=float((d > 5).mean() * 100), worse_pct=float((d < -5).mean() * 100),
                         unchanged_pct=float((np.abs(d) <= 5).mean() * 100), mean_delta_iou=float(d.mean()))
        stats[tag] = st
        g = lambda e: e['iou_gate'] - e['iou_orig']
        order = sorted(eps, key=g)
        draw(order[::-1][:4], f'{OUT}/improved_{tag}.png', f'{name} (fold {fold}): largest improvements of the final method')
        draw(order[:4], f'{OUT}/worse_{tag}.png', f'{name} (fold {fold}): largest drops of the final method')
        pool += eps
        print(tag, json.dumps(st), flush=True)
    json.dump(stats, open(f'{OUT}/stats.json', 'w'), indent=1)
    g = lambda e: e['iou_gate'] - e['iou_orig']
    draw(pick(sorted(pool, key=g, reverse=True), lambda e: g(e) > 0), f'{OUT}/best_improved.png',
         'Clear improvements: Self-Support completes partially found objects / parts')
    draw(pick(sorted(pool, key=g), lambda e: g(e) < 0), f'{OUT}/clear_worse.png',
         'Remaining failures of the final method')
    fixed = lambda e: (e['iou_gate'] - e['iou_ss'])
    draw(pick(sorted(pool, key=fixed, reverse=True), lambda e: fixed(e) > 5 and e['iou_ss'] < e['iou_orig']),
         f'{OUT}/leaks_fixed.png', 'Leaks of plain Self-Support that the leak gate undoes')
    print('done')


if __name__ == '__main__':
    with torch.no_grad():
        main()
