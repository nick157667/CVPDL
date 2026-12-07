"""Per-episode analytics data for the final method (analysis only, no tuning).

For the first N test episodes of several (dataset, fold) pairs, runs
  original INSID3 / Self-Support only / Self-Support + leak gate (final)
with the authors' setup (data_ref, official images; no CRF for speed) and stores
per episode: class, GT area, intersection/union of all three, whether the gate
fired, and a pipeline diagnosis of the final method on the target
(candidates on GT? seed cluster on GT?).

Usage (insid3/, env insid3-ref): python tools/analytics_data.py <out.json> [N]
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

out, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 150
JOBS = [('coco', 0), ('coco', 2), ('lvis', 0), ('lvis', 3), ('pascal_part', 1), ('pascal_part', 2),
        ('paco_part', 2), ('suim', 0), ('isaid', 1), ('isic', 0), ('lung', 0)]
enc = _build_encoder('large').cuda().eval()
kw = dict(encoder=enc, resize_to_orig_size=False, fast_ops=True, cluster_method='scipy')
mo, ms = INSID3(**kw), INSID3(self_support=0.5, **kw)
mg = INSID3(self_support=0.5, ss_max_ref_drop=0.10, **kw)

# hooks on the final model: candidate mask + first seed cluster
rec = {}
orig_loc, orig_sa = mg._locate_candidates, mg._seed_and_aggregate
def loc(*a, **k):
    o = orig_loc(*a, **k); rec['cand'] = o.clone(); return o
def sa(cand, labels, protos, K, refp, *a, **k):
    out = orig_sa(cand, labels, protos, K, refp, *a, **k)
    if 'seed' not in rec:
        matched = cand & (labels >= 0)
        if matched.sum() > 0:
            ids = labels[matched].unique()
            rec['seed'] = labels == ids[int(mg._proto_sim(protos[ids].T, refp).argmax())]
        rec['m1'] = out.clone()
    return out
mg._locate_candidates, mg._seed_and_aggregate = loc, sa

rows = []
for ds_name, fold in JOBS:
    np.random.seed(0); random.seed(0); torch.manual_seed(0)
    ds = build_dataset(ds_name, SimpleNamespace(data_root='data_ref', fold=fold, shots=1, coco_split='val'))
    for i in range(min(N, len(ds))):
        b = ds[i]
        r = dict(ds=ds_name, fold=fold, ep=i, cls=int(b['class_id']))
        for tag, m in (('o', mo), ('s', ms), ('g', mg)):
            rec.clear()
            m.set_reference(b['ref_imgs'][0], b['ref_masks'][0]); m.set_target(b['tgt_img'])
            p = m.segment()
            gt = F.interpolate(b['tgt_mask'][None, None].float(), size=p.shape, mode='nearest')[0, 0].cuda() > 0.5
            inter, union = Evaluator.classify_prediction(p, gt, tgt_ignore_idx=b.get('tgt_ignore_idx'))
            r[f'i_{tag}'], r[f'u_{tag}'] = float(inter[1]), float(union[1])
            r[f'area_{tag}'] = float(p.float().mean())
            if tag == 'g':
                r['gt_area'] = float(gt.float().mean())
                if 'cand' in rec:
                    h, w = rec['cand'].shape
                    g64 = F.interpolate(gt[None, None].float(), size=(h, w), mode='area')[0, 0] > 0.3
                    r['cand_any'] = bool(rec['cand'].any())
                    r['cand_on_gt'] = bool((rec['cand'] & g64).any())
                    r['seed_on_gt'] = bool((rec['seed'] & g64).any()) if 'seed' in rec else False
        r['gate_fired'] = abs(r['i_g'] - r['i_s']) + abs(r['u_g'] - r['u_s']) > 0
        rows.append(r)
    print(ds_name, fold, len(rows), flush=True)
    json.dump(rows, open(out, 'w'))
print('saved', out)
