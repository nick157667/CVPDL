"""Collect per-episode data to analyse when Self-Support helps or hurts.
TRAINING splits only (COCO-20i trn, LVIS trn), official images, no CRF.

For each episode: class id, intersection/union of original and of SS
(so that the class-aggregated mIoU of ANY gating rule can be recomputed
exactly), plus the inference-time signals recorded by the model hook.

Usage (insid3/, env insid3-ref): python tools/ss_failure_data.py <out.json> [n_per_fold]
"""
import json, random, sys
sys.path.insert(0, '.')
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from datasets import build_dataset
from models import _build_encoder
from models.insid3 import INSID3
from utils.metrics import Evaluator

out, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 500
enc = _build_encoder('large').cuda().eval()
kw = dict(encoder=enc, resize_to_orig_size=False, fast_ops=True, cluster_method='scipy')
m0, m1 = INSID3(**kw), INSID3(self_support=0.5, **kw)
m1.collect_ss_info = True
rows = []
for ds_name in ('coco', 'lvis'):
    for fold in (0, 1):
        np.random.seed(0); random.seed(0); torch.manual_seed(0)
        ds = build_dataset(ds_name, SimpleNamespace(data_root='data_ref', fold=fold, shots=1, coco_split='trn'))
        for i in range(n):
            b = ds[i]
            rec = dict(ds=ds_name, fold=fold, ep=i, cls=int(b['class_id']))
            for tag, m in (('o', m0), ('s', m1)):
                m.last_ss_info = None
                m.set_reference(b['ref_imgs'][0], b['ref_masks'][0]); m.set_target(b['tgt_img'])
                p = m.segment()
                gt = F.interpolate(b['tgt_mask'][None, None].float(), size=p.shape, mode='nearest')[0, 0].cuda() > 0.5
                inter, union = Evaluator.classify_prediction(p, gt, tgt_ignore_idx=b.get('tgt_ignore_idx'))
                rec[f'i_{tag}'] = float(inter[1]); rec[f'u_{tag}'] = float(union[1])
                rec['gt_area'] = float(gt.float().mean())
            rec.update(m1.last_ss_info or {})
            rows.append(rec)
        print(ds_name, fold, 'done', len(rows), flush=True)
        json.dump(rows, open(out, 'w'))
print('saved', out)
