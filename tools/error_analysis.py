"""Per-episode error analysis on a split: IoU histogram, empty predictions,
and the IoU upper bound of a 64x64 patch-resolution mask (GT down/up-sampled).
Usage: python tools/error_analysis.py <dataset> <fold> <n> [coco_split]"""
import sys, random, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '.')
from types import SimpleNamespace
from datasets import build_dataset
from models import build_insid3

ds_name, fold, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
split = sys.argv[4] if len(sys.argv) > 4 else 'val'
np.random.seed(0); random.seed(0); torch.manual_seed(0)
ds = build_dataset(ds_name, SimpleNamespace(data_root='data', fold=fold, shots=1, coco_split=split))
import os
m = build_insid3(cluster_method='scipy', fast_ops=True, resize_to_orig_size=False,
                self_support=float(os.environ.get('SS', '0')))
ious, ub, area, empt = [], [], [], 0
for i in range(n):
    b = ds[i]
    m.set_reference(b['ref_imgs'][0], b['ref_masks'][0]); m.set_target(b['tgt_img'])
    p = m.segment()
    gt = F.interpolate(b['tgt_mask'][None, None].float(), size=p.shape, mode='nearest')[0, 0].cuda() > 0.5
    u = (p | gt).sum().item(); ious.append((p & gt).sum().item() / max(u, 1))
    g64 = F.interpolate(gt[None, None].float(), size=(64, 64), mode='bilinear') > 0.5
    gup = F.interpolate(g64.float(), size=p.shape, mode='bilinear')[0, 0] > 0.5
    ub.append((gup & gt).sum().item() / max((gup | gt).sum().item(), 1))
    area.append(gt.float().mean().item()); empt += int(p.sum() == 0)
ious, ub, area = map(np.array, (ious, ub, area))
print(f'episodes {n}: mean IoU {ious.mean()*100:.1f}, empty preds {empt}')
for lo, hi in [(0, .1), (.1, .5), (.5, .8), (.8, 1.01)]:
    sel = (ious >= lo) & (ious < hi)
    print(f'  IoU in [{lo},{hi}): {sel.mean()*100:5.1f}% of episodes')
print(f'IoU<0.1 episodes = {(ious<.1).mean()*100:.1f}%  -> localisation failures')
print(f'64x64 resolution upper bound: mean {ub.mean()*100:.1f}; on episodes with IoU>=0.5 our IoU {ious[ious>=.5].mean()*100:.1f} vs bound {ub[ious>=.5].mean()*100:.1f}')
small = area < np.median(area)
print(f'small objects: IoU {ious[small].mean()*100:.1f}, large: {ious[~small].mean()*100:.1f}')
