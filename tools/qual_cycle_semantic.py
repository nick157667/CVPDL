"""Slide images for the newest image method: original INSID3 vs. --cycle-semantic, every test episode.

Same conditions as the reported test numbers (inference_segmentation.py with num_workers=0): 1 reference,
CRF, seed 0 set once per (dataset, fold), episodes taken in order. Covers every fold of the paper's 8
datasets. Every image is saved on its own (no titles, no axes, mask drawn on top) for slides:

  <out>/<dataset>/f<fold>/<episode>/1_source.jpg   reference image + its mask (red)
                                    2_target.jpg   target image + ground truth (blue)
                                    3_insid3.jpg   target + original INSID3 (orange)
                                    4_ours.jpg     target + cycle-semantic (green)
  <out>/<dataset>/f<fold>/progress.csv             per-episode IoU, appended as episodes finish
  <out>/<dataset>/episodes.csv                     (merge) all folds, largest gain first
  <out>/summary.csv                                (merge) per-dataset counts and mean IoU

Work is split into (dataset, fold) units spread over --workers processes. A rerun skips the episodes
already in progress.csv (their samples are still drawn, so the random sequence stays the same).

Usage (repo root, env insid3-ref):
  python tools/qual_cycle_semantic.py run --worker 0 --workers 4     # one process per worker id
  python tools/qual_cycle_semantic.py merge                          # anytime; partial results are fine
"""
import argparse
import csv
import os
import random
import sys
import time
import traceback
sys.path.insert(0, '.')
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_erosion

DATASETS = [  # (dataset, number of folds, folder name, approx. episodes per fold -- only for balancing)
    ('coco', 4, 'COCO-20i', 1000),
    ('lvis', 10, 'LVIS-92i', 2300),
    ('pascal_part', 4, 'PASCAL-Part', 2115),
    ('paco_part', 4, 'PACO-Part', 2500),
    ('isic', 1, 'ISIC', 600),
    ('suim', 1, 'SUIM', 3859),
    ('isaid', 3, 'iSAID', 3354),
    ('lung', 1, 'Chest-X-ray', 600),
]
RED, BLUE, GREEN, ORANGE = (237, 69, 71), (38, 125, 224), (0, 184, 148), (245, 115, 48)
MAX_SIDE = 1600   # larger images (e.g. chest X-rays, ~3000 px) are shrunk for slides
FIELDS = ['episode', 'class_id', 'iou_insid3', 'iou_ours']


def paint(img, mask, color, alpha=0.5):
    """Image with the mask filled at `alpha` and its outline drawn solid (width scales with size)."""
    img = np.asarray(img.convert('RGB')).astype(np.float32)
    m = np.asarray(mask).astype(bool)
    if m.shape != img.shape[:2]:   # some datasets store masks at a different resolution
        m = F.interpolate(torch.tensor(m)[None, None].float(), size=img.shape[:2], mode='nearest')[0, 0].numpy() > 0.5
    c = np.array(color, dtype=np.float32)
    out = img.copy()
    out[m] = (1 - alpha) * img[m] + alpha * c
    if m.any():
        edge = max(2, round(max(m.shape) / 300))
        out[m & ~binary_erosion(m, iterations=edge)] = c
    out = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    if max(out.size) > MAX_SIDE:
        r = MAX_SIDE / max(out.size)
        out = out.resize((round(out.width * r), round(out.height * r)), Image.LANCZOS)
    return out


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return 100.0 * np.logical_and(a, b).sum() / u if u else 100.0


def to_np(mask, shape):
    m = mask.float()[None, None].cpu()
    return (F.interpolate(m, size=shape, mode='nearest')[0, 0] > 0.5).numpy()


def assignment(n_workers):
    """(dataset, fold, folder) units per worker: largest first onto the least-loaded worker."""
    units = sorted(((w, ds, f, folder) for ds, nf, folder, w in DATASETS for f in range(nf)),
                   key=lambda u: -u[0])
    load, out = [0] * n_workers, [[] for _ in range(n_workers)]
    for w, ds, f, folder in units:
        k = load.index(min(load))
        load[k] += w
        out[k].append((ds, f, folder))
    return out, load


def read_progress(path):
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        return {int(r['episode']): r for r in csv.DictReader(fh)}


def run_unit(models, ds_name, fold, folder, out, limit):
    from datasets import build_dataset
    np.random.seed(0); random.seed(0); torch.manual_seed(0)
    ds = build_dataset(ds_name, SimpleNamespace(data_root='data_ref', fold=fold, shots=1, coco_split='val'))
    base = f'{out}/{folder}/f{fold}'
    os.makedirs(base, exist_ok=True)
    n = len(ds) if limit <= 0 else min(limit, len(ds))
    with open(f'{base}/total.txt', 'w') as fh:
        fh.write(f'{len(ds)}\n')
    prog = f'{base}/progress.csv'
    done = read_progress(prog)
    new_file = not os.path.exists(prog)
    fh = open(prog, 'a', newline='')
    wr = csv.DictWriter(fh, fieldnames=FIELDS)
    if new_file:
        wr.writeheader(); fh.flush()
    t0, n_new = time.time(), 0
    print(f'[{folder} f{fold}] {len(ds)} episodes, {len(done)} already done', flush=True)
    for i in range(n):
        b = ds[i]   # always drawn so later episodes get the same random samples as a full run
        if i in done:
            continue
        try:
            gt = b['tgt_mask'].numpy() > 0.5
            preds = []
            for m in models:
                m.set_reference(b['ref_imgs'][0], b['ref_masks'][0]); m.set_target(b['tgt_img'])
                preds.append(to_np(m.segment(), gt.shape))
            d = f'{base}/{i:04d}'
            os.makedirs(d, exist_ok=True)
            paint(b['ref_imgs'][0], b['ref_masks'][0].numpy() > 0.5, RED).save(f'{d}/1_source.jpg', quality=95)
            paint(b['tgt_img'], gt, BLUE).save(f'{d}/2_target.jpg', quality=95)
            paint(b['tgt_img'], preds[0], ORANGE).save(f'{d}/3_insid3.jpg', quality=95)
            paint(b['tgt_img'], preds[1], GREEN).save(f'{d}/4_ours.jpg', quality=95)
            wr.writerow({'episode': f'{i:04d}', 'class_id': int(b['class_id']),
                         'iou_insid3': f'{iou(preds[0], gt):.1f}', 'iou_ours': f'{iou(preds[1], gt):.1f}'})
            fh.flush()   # written only after the 4 images, so a killed run redoes this episode
        except Exception:
            print(f'[{folder} f{fold}] episode {i} failed:\n{traceback.format_exc()}', flush=True)
            continue
        n_new += 1
        if n_new % 100 == 0:
            el = time.time() - t0
            print(f'[{folder} f{fold}] {i + 1}/{n}  {el / n_new:.2f} s/ep  '
                  f'~{(n - i - 1) * el / n_new / 60:.0f} min left in this fold', flush=True)
    fh.close()
    print(f'[{folder} f{fold}] finished: {n_new} new episodes in {(time.time() - t0) / 60:.1f} min', flush=True)


def cmd_run(a):
    from models import _build_encoder
    from models.insid3 import INSID3
    units = assignment(a.workers)[0][a.worker]
    print(f'worker {a.worker}/{a.workers}: ' + ', '.join(f'{u[2]} f{u[1]}' for u in units), flush=True)
    enc = _build_encoder('large').cuda().eval()
    kw = dict(encoder=enc, resize_to_orig_size=True, mask_refiner='crf', fast_ops=True, cluster_method='scipy')
    models = (INSID3(**kw), INSID3(cycle_semantic=True, **kw))
    for ds_name, fold, folder in units:
        run_unit(models, ds_name, fold, folder, a.out, a.limit)
    print('worker done', flush=True)


def cmd_merge(a):
    summary = []
    for ds_name, nf, folder, _ in DATASETS:
        rows, total = [], 0
        for f in range(nf):
            base = f'{a.out}/{folder}/f{f}'
            if os.path.exists(f'{base}/total.txt'):
                total += int(open(f'{base}/total.txt').read())
            for r in read_progress(f'{base}/progress.csv').values():
                x, y = float(r['iou_insid3']), float(r['iou_ours'])
                rows.append((f, r['episode'], r['class_id'], x, y, y - x))
        if not rows:
            continue
        rows.sort(key=lambda r: -r[5])
        with open(f'{a.out}/{folder}/episodes.csv', 'w') as fh:
            fh.write('fold,episode,class_id,iou_insid3,iou_ours,delta,folder\n')
            fh.writelines(f'{f},{e},{c},{x:.1f},{y:.1f},{dl:+.1f},f{f}/{e}\n' for f, e, c, x, y, dl in rows)
        dl = np.array([r[5] for r in rows])
        s = dict(dataset=folder, done=len(rows), total=total or '?',
                 better_pct=f'{(dl > 5).mean() * 100:.0f}', worse_pct=f'{(dl < -5).mean() * 100:.0f}',
                 mean_iou_insid3=f'{np.mean([r[3] for r in rows]):.1f}',
                 mean_iou_ours=f'{np.mean([r[4] for r in rows]):.1f}')
        summary.append(s)
        print(f"{folder}: {s['done']}/{s['total']} episodes, ours better by >5 IoU in {s['better_pct']}%, "
              f"worse in {s['worse_pct']}%, mean IoU {s['mean_iou_insid3']} -> {s['mean_iou_ours']}")
    if summary:
        with open(f'{a.out}/summary.csv', 'w', newline='') as fh:
            wr = csv.DictWriter(fh, fieldnames=list(summary[0]))
            wr.writeheader(); wr.writerows(summary)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'merge', 'plan'])
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0, help='only the first N episodes of each fold (testing)')
    ap.add_argument('--out', default='outputs/report/slides_cycle_semantic')
    a = ap.parse_args()
    if a.cmd == 'plan':
        units, load = assignment(a.workers)
        for k, (u, l) in enumerate(zip(units, load)):
            print(f'worker {k} (~{l} episodes): ' + ', '.join(f'{x[2]} f{x[1]}' for x in u))
    elif a.cmd == 'merge':
        cmd_merge(a)
    else:
        with torch.no_grad():
            cmd_run(a)
