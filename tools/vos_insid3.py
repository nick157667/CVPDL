"""Training-free video object segmentation (DAVIS 2017, semi-supervised, 480p)
built on INSID3 (+ our Self-Support / leak gate).

Per object, frame 0 + its ground-truth mask is the given reference. Options:
  --method {orig,ss,gate}   image-level segmenter (original / Self-Support / + leak gate)
  --memory                  also use the PREVIOUS frame's prediction as a 2nd reference
                            (2-shot; tracks appearance changes over time)
  --loc R                   location prior: keep only predicted connected components that
                            touch the previous prediction dilated by R pixels (0 = off);
                            blocks look-alike objects elsewhere (e.g. other people)
Metric: DAVIS region similarity J = mean IoU over frames per object, averaged over objects.
Results are written per video (resumable).

Usage (insid3/, env insid3-ref):
  python tools/vos_insid3.py --split train --videos 15 --method gate --memory --loc 40 --out o.json
  add --save-masks DIR to store predicted masks for visualisation
"""
import argparse, json, os, sys, time
sys.path.insert(0, '.')

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

from models import build_insid3

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='data_ref/DAVIS/DAVIS')
ap.add_argument('--split', default='val', choices=['train', 'val'])
ap.add_argument('--videos', type=int, default=0, help='first N videos only (0 = all)')
ap.add_argument('--method', default='gate', choices=['orig', 'ss', 'gate'])
ap.add_argument('--memory', action='store_true')
ap.add_argument('--loc', type=int, default=0)
ap.add_argument('--crf', action='store_true')
ap.add_argument('--out', required=True)
ap.add_argument('--save-masks', default='')
args = ap.parse_args()

# deterministic GPU kernels (same as inference_segmentation.py) -> repeatable results
torch.manual_seed(0); np.random.seed(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

kw = dict(cluster_method='scipy', fast_ops=True, mask_refiner='crf' if args.crf else 'bilinear')
if args.method in ('ss', 'gate'):
    kw['self_support'] = 0.5
if args.method == 'gate':
    kw['ss_max_ref_drop'] = 0.10
model = build_insid3(**kw).eval()


def location_prior(pred: np.ndarray, prev: np.ndarray, r: int) -> np.ndarray:
    """Keep connected components of pred that intersect prev dilated by r px."""
    if r <= 0 or not prev.any() or not pred.any():
        return pred
    near = ndimage.binary_dilation(prev, iterations=r)
    lab, n = ndimage.label(pred)
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[near & pred])] = True
    keep[0] = False
    out = keep[lab]
    return out if out.any() else pred   # object moved far: fall back to raw prediction


seqs = open(os.path.join(args.root, f'ImageSets/2017/{args.split}.txt')).read().split()
if args.videos:
    seqs = seqs[:args.videos]
res = json.load(open(args.out))['J_per_object'] if os.path.exists(args.out) else {}
t0 = time.time()
with torch.no_grad():
    for si, seq in enumerate(seqs):
        if any(k.startswith(seq + '/') for k in res):
            continue
        img_dir = os.path.join(args.root, 'JPEGImages/480p', seq)
        ann_dir = os.path.join(args.root, 'Annotations/480p', seq)
        frames = sorted(f[:-4] for f in os.listdir(img_dir) if f.endswith('.jpg'))
        imgs = [Image.open(os.path.join(img_dir, f + '.jpg')).convert('RGB') for f in frames]
        ann0 = np.array(Image.open(os.path.join(ann_dir, frames[0] + '.png')))
        for obj in [int(o) for o in np.unique(ann0) if o not in (0, 255)]:
            first_mask = ann0 == obj
            prev, ious = first_mask, []
            for t in range(1, len(frames)):
                model.set_reference(imgs[0], torch.tensor(first_mask))
                if args.memory and prev.any():
                    model.set_reference(imgs[t - 1], torch.tensor(prev))
                model.set_target(imgs[t])
                pred = model.segment().cpu().numpy()
                pred = location_prior(pred, prev, args.loc)
                gt = np.array(Image.open(os.path.join(ann_dir, frames[t] + '.png'))) == obj
                u = np.logical_or(pred, gt).sum()
                ious.append(1.0 if u == 0 else np.logical_and(pred, gt).sum() / u)
                if args.save_masks:
                    d = os.path.join(args.save_masks, seq, str(obj)); os.makedirs(d, exist_ok=True)
                    Image.fromarray(pred.astype(np.uint8) * 255).save(os.path.join(d, frames[t] + '.png'))
                if pred.any():
                    prev = pred
            res[f'{seq}/{obj}'] = float(np.mean(ious))
        json.dump({'args': vars(args), 'J_per_object': res, 'J_mean': float(np.mean(list(res.values())))},
                  open(args.out, 'w'), indent=1)
        print(f'[{si + 1}/{len(seqs)}] {seq}: J so far {100 * np.mean(list(res.values())):.1f} ({time.time() - t0:.0f}s)', flush=True)
print(f'J mean = {100 * np.mean(list(res.values())):.1f} over {len(res)} objects  ({vars(args)})')
