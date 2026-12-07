"""Diagnostic for "cycle-consistent hypothesis selection" (TRAINING splits only).

Hypothesis: the reference mask is the only ground truth available at test time. A correct
target prediction, used as a new reference, should segment the ORIGINAL reference image back
into (roughly) its known mask; a wrong one (wrong seed, leak, wrong granularity) should not.
So the back-prediction IoU ("cycle score") can rank several candidate target masks.

For every episode a pool of candidate target masks is produced:
  gate  final method (Self-Support + leak gate)     <- current default
  orig  original INSID3
  ss    Self-Support without gate
  r1,r2 original pipeline seeded from the 2nd / 3rd most reference-similar cluster
  t5,t7 original pipeline with clustering threshold tau 0.5 / 0.7 (finer / coarser)
For each candidate: intersection/union with the target GT (class-level mIoU of any selection
rule can be recomputed exactly) and the cycle score (IoU of the back-prediction with the
reference GT mask). Also stores reference / target object areas.

Usage (insid3/, env insid3-ref): python tools/cycle_diag.py <out.json> [n_per_job]
"""
import json, random, sys, time
sys.path.insert(0, '.')
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from datasets import build_dataset
from models import _build_encoder
from models.insid3 import INSID3

out, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 250
JOBS = [('coco', 0), ('coco', 1), ('lvis', 0)]
enc = _build_encoder('large').cuda().eval()
kw = dict(encoder=enc, resize_to_orig_size=False, fast_ops=True, cluster_method='scipy')
m_base = INSID3(**kw)
m_ss = INSID3(self_support=0.5, **kw)
m_gate = INSID3(self_support=0.5, ss_max_ref_drop=0.10, **kw)
m_cyc = INSID3(**kw)                       # back-prediction model (original INSID3)


def run(m, ref_img, ref_mask, tgt_img, seed_rank=0, tau=None):
    m.seed_rank = seed_rank
    t0 = m.tau
    if tau is not None:
        m.tau = tau
    m.set_reference(ref_img, ref_mask); m.set_target(tgt_img)
    p = m.segment()
    m.tau, m.seed_rank = t0, 0
    return p


def iou(a, b):
    u = float((a | b).sum()); return 1.0 if u == 0 else float((a & b).sum()) / u


rows, t_start = [], time.time()
with torch.no_grad():
    for ds_name, fold in JOBS:
        np.random.seed(0); random.seed(0); torch.manual_seed(0)
        ds = build_dataset(ds_name, SimpleNamespace(data_root='data_ref', fold=fold, shots=1, coco_split='trn'))
        for i in range(min(n, len(ds))):
            b = ds[i]
            ref_img, ref_mask, tgt_img = b['ref_imgs'][0], b['ref_masks'][0], b['tgt_img']
            cands = {
                'gate': run(m_gate, ref_img, ref_mask, tgt_img),
                'orig': run(m_base, ref_img, ref_mask, tgt_img),
                'ss': run(m_ss, ref_img, ref_mask, tgt_img),
                'r1': run(m_base, ref_img, ref_mask, tgt_img, seed_rank=1),
                'r2': run(m_base, ref_img, ref_mask, tgt_img, seed_rank=2),
                't5': run(m_base, ref_img, ref_mask, tgt_img, tau=0.5),
                't7': run(m_base, ref_img, ref_mask, tgt_img, tau=0.7),
            }
            shape = cands['gate'].shape
            gt = F.interpolate(b['tgt_mask'][None, None].float(), size=shape, mode='nearest')[0, 0].cuda() > 0.5
            rgt = F.interpolate(ref_mask[None, None].float(), size=shape, mode='nearest')[0, 0].cuda() > 0.5
            rec = dict(ds=ds_name, fold=fold, ep=i, cls=int(b['class_id']),
                       gt_area=float(gt.float().mean()), ref_area=float(rgt.float().mean()))
            done = {}   # identical masks share one back-prediction
            for k, mk in cands.items():
                rec[f'i_{k}'] = float((mk & gt).sum()); rec[f'u_{k}'] = float((mk | gt).sum())
                rec[f'a_{k}'] = float(mk.float().mean())
                key = next((k2 for k2, m2 in done.items() if torch.equal(m2, mk)), None)
                if key is not None:
                    rec[f'c_{k}'] = rec[f'c_{key}']
                elif not mk.any():
                    rec[f'c_{k}'] = 0.0
                else:
                    back = run(m_cyc, tgt_img, mk.float(), ref_img)
                    back = F.interpolate(back[None, None].float(), size=shape, mode='nearest')[0, 0] > 0.5
                    rec[f'c_{k}'] = iou(back, rgt)
                done[k] = mk
            rows.append(rec)
            if (len(rows)) % 25 == 0:
                print(f'{len(rows)} episodes ({time.time() - t_start:.0f}s)', flush=True)
                json.dump(rows, open(out, 'w'))
json.dump(rows, open(out, 'w'))
print('done', len(rows))
