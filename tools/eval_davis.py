"""DAVIS 2017 (semi-supervised val, 480p) with INSID3 as a training-free,
memory-less video object segmenter: for every object, the FIRST frame and its
mask are the in-context reference and every later frame is a target.

Reports the DAVIS region similarity J (mean IoU per object over frames,
averaged over objects). No boundary F, no temporal propagation.

Usage (insid3/, env insid3-ref):
  python tools/eval_davis.py <variant: orig|ss|gate> <out.json> [--crf] [--max-videos N]
"""
import argparse, json, os, sys, time
sys.path.insert(0, '.')

import numpy as np
import torch
from PIL import Image

from models import build_insid3

ap = argparse.ArgumentParser()
ap.add_argument('variant', choices=['orig', 'ss', 'gate'])
ap.add_argument('out')
ap.add_argument('--root', default='data_ref/DAVIS/DAVIS')
ap.add_argument('--crf', action='store_true')
ap.add_argument('--max-videos', type=int, default=0)
args = ap.parse_args()

kw = dict(cluster_method='scipy', fast_ops=True, mask_refiner='crf' if args.crf else 'bilinear')
if args.variant in ('ss', 'gate'):
    kw['self_support'] = 0.5
if args.variant == 'gate':
    kw['ss_max_ref_drop'] = 0.10
model = build_insid3(**kw).eval()

seqs = open(os.path.join(args.root, 'ImageSets/2017/val.txt')).read().split()
if args.max_videos:
    seqs = seqs[:args.max_videos]
res, t0 = {}, time.time()
with torch.no_grad():
    for si, seq in enumerate(seqs):
        img_dir = os.path.join(args.root, 'JPEGImages/480p', seq)
        ann_dir = os.path.join(args.root, 'Annotations/480p', seq)
        frames = sorted(f[:-4] for f in os.listdir(img_dir) if f.endswith('.jpg'))
        ann0 = np.array(Image.open(os.path.join(ann_dir, frames[0] + '.png')))
        ref_img = Image.open(os.path.join(img_dir, frames[0] + '.jpg')).convert('RGB')
        for obj in [int(o) for o in np.unique(ann0) if o not in (0, 255)]:
            ref_mask = torch.tensor(ann0 == obj)
            ious = []
            for fr in frames[1:]:
                gt = np.array(Image.open(os.path.join(ann_dir, fr + '.png'))) == obj
                model.set_reference(ref_img, ref_mask)
                model.set_target(Image.open(os.path.join(img_dir, fr + '.jpg')).convert('RGB'))
                pred = model.segment().cpu().numpy()
                u = np.logical_or(pred, gt).sum()
                ious.append(1.0 if u == 0 else np.logical_and(pred, gt).sum() / u)
            res[f'{seq}/{obj}'] = float(np.mean(ious))
        print(f'[{si + 1}/{len(seqs)}] {seq}: objects {sum(k.startswith(seq + "/") for k in res)}, '
              f'J so far {100 * np.mean(list(res.values())):.1f}  ({time.time() - t0:.0f}s)', flush=True)
        json.dump({'variant': args.variant, 'crf': args.crf, 'J_per_object': res,
                   'J_mean': float(np.mean(list(res.values())))}, open(args.out, 'w'), indent=1)
print(f'J mean ({args.variant}) = {100 * np.mean(list(res.values())):.1f} over {len(res)} objects')
