"""Diagnose localisation failures (IoU<0.1): where does the pipeline break?
(a) no candidate patch on GT, (b) candidates hit GT but the seed cluster is
off-GT, (c) seed on GT but final mask still fails.  Uses self-support=SS env.
Usage: python tools/failure_diag.py <n> [fold]"""
import os, sys, random, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '.')
from types import SimpleNamespace
from datasets import build_dataset
from models import build_insid3
import models.insid3 as M

n = int(sys.argv[1]); fold = int(sys.argv[2]) if len(sys.argv) > 2 else 0
np.random.seed(0); random.seed(0); torch.manual_seed(0)
ds = build_dataset('coco', SimpleNamespace(data_root='data', fold=fold, shots=1, coco_split='trn'))
m = build_insid3(cluster_method='scipy', fast_ops=True, resize_to_orig_size=False,
                 self_support=float(os.environ.get('SS', '0')))
rec = {}
orig_loc, orig_sa = m._locate_candidates, m._seed_and_aggregate
def loc(*a, **k):
    out = orig_loc(*a, **k); rec['cand'] = out.clone(); return out
def sa(cand, labels, protos, K, refp, *a, **k):
    if 'seed' not in rec:
        matched = cand & (labels >= 0)
        if matched.sum() > 0:
            ids = labels[matched].unique()
            cs = m._proto_sim(protos[ids].T, refp)
            rec['seed'] = labels == ids[int(cs.argmax())]
    return orig_sa(cand, labels, protos, K, refp, *a, **k)
m._locate_candidates, m._seed_and_aggregate = loc, sa
cnt = {'a_no_candidate_on_gt': 0, 'b_wrong_seed': 0, 'c_seed_ok_mask_bad': 0, 'empty_candidates': 0}
fails = 0; areas = []
for i in range(n):
    b = ds[i]; rec.clear()
    m.set_reference(b['ref_imgs'][0], b['ref_masks'][0]); m.set_target(b['tgt_img'])
    p = m.segment()
    gt = F.interpolate(b['tgt_mask'][None, None].float(), size=p.shape, mode='nearest')[0, 0].cuda() > 0.5
    iou = (p & gt).sum().item() / max((p | gt).sum().item(), 1)
    if iou >= 0.1: continue
    fails += 1; areas.append(gt.float().mean().item())
    g64 = F.interpolate(gt[None, None].float(), size=rec['cand'].shape, mode='area')[0, 0] > 0.3
    if rec['cand'].sum() == 0: cnt['empty_candidates'] += 1
    elif (rec['cand'] & g64).sum() == 0: cnt['a_no_candidate_on_gt'] += 1
    elif 'seed' in rec and (rec['seed'] & g64).sum() == 0: cnt['b_wrong_seed'] += 1
    else: cnt['c_seed_ok_mask_bad'] += 1
print(f'{fails}/{n} failures (IoU<0.1); median GT area of failures {np.median(areas)*100:.2f}% of image')
for k, v in cnt.items(): print(f'  {k}: {v}')
