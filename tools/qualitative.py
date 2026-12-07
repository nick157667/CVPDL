"""Qualitative comparison: original INSID3 vs. ours (pooled clustering).

For N random episodes of a dataset, plots one row per episode:
  reference+mask | target+GT | original pred (IoU) | ours pred (IoU) |
  original clusters | ours clusters

Usage: python tools/qualitative.py <dataset> <fold> <n> <out.png> [seed]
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
from utils.clustering import agglomerative_clustering, pooled_agglomerative_clustering


def overlay(img, mask, color):
    img = np.asarray(img).astype(np.float32) / 255
    m = mask.astype(bool)
    out = img.copy()
    out[m] = 0.45 * img[m] + 0.55 * np.array(color)
    return out


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return 100.0 * np.logical_and(a, b).sum() / u if u else 100.0


def clusters_rgb(labels, rng):
    pal = rng.random((int(labels.max()) + 1, 3))
    return pal[labels]


def main(dataset, fold, n, out, seed=0):
    np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)
    ds = build_dataset(dataset, SimpleNamespace(data_root='data', fold=fold, shots=1))
    enc = _build_encoder('large').cuda().eval()
    kw = dict(encoder=enc, resize_to_orig_size=True, fast_ops=True)
    models = {'original': INSID3(cluster_method='dense', **kw),
              'ours (pooled)': INSID3(cluster_method='pooled', **kw)}
    idxs = sorted(random.sample(range(len(ds)), n))
    fig, axes = plt.subplots(n, 6, figsize=(24, 4 * n))
    rng = np.random.default_rng(0)
    for r, i in enumerate(idxs):
        b = ds[i]
        gt = b['tgt_mask'].numpy() > 0.5
        preds, clus = {}, {}
        for name, m in models.items():
            m.set_reference(b['ref_imgs'][0], b['ref_masks'][0])
            m.set_target(b['tgt_img'])
            p = m.segment().cpu().numpy()
            p = np.array(F.interpolate(torch.tensor(p)[None, None].float(), size=gt.shape)[0, 0] > 0.5)
            preds[name] = p
        # cluster maps of the target (same features for both)
        with torch.no_grad():
            m0 = models['original']
            m0.set_target(b['tgt_img'])
            f = F.normalize(m0._extract_features(m0._tgt_image.unsqueeze(0))[0, 0].float(), dim=0)
            m0.reset_state()
        C, h, w = f.shape
        X = f.reshape(C, -1).T.contiguous()
        clus['original'] = agglomerative_clustering(X, 0.6).reshape(h, w).cpu().numpy()
        clus['ours (pooled)'] = pooled_agglomerative_clustering(X, 0.6, h, w).reshape(h, w).cpu().numpy()

        ax = axes[r]
        ax[0].imshow(overlay(b['ref_imgs'][0], b['ref_masks'][0].numpy() > 0.5, (1, 0.2, 0.2))); ax[0].set_title('reference + mask')
        ax[1].imshow(overlay(b['tgt_img'], gt, (0.2, 0.4, 1))); ax[1].set_title('target + GT')
        for j, name in enumerate(models):
            ax[2 + j].imshow(overlay(b['tgt_img'], preds[name], (0.1, 0.8, 0.2)))
            ax[2 + j].set_title(f'{name}: IoU {iou(preds[name], gt):.1f}')
            ax[4 + j].imshow(clusters_rgb(clus[name], rng), interpolation='nearest')
            ax[4 + j].set_title(f'{name} clusters (K={int(clus[name].max()) + 1})')
        for a in ax:
            a.axis('off')
    plt.tight_layout()
    plt.savefig(out, dpi=70)
    print('saved', out)


if __name__ == '__main__':
    a = sys.argv
    main(a[1], int(a[2]), int(a[3]), a[4], int(a[5]) if len(a) > 5 else 0)
