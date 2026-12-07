"""Round-2 diagnostic: can the clustering granularity tau be chosen per episode at test time?
TRAINING splits only (COCO-20i trn f0/f1, LVIS trn f0), no CRF.

For tau in TAUS, the final method (Self-Support + leak gate) is run with that tau. Stored per
episode and tau: intersection/union with the target GT, predicted area, and two test-time
signals:
  ref_purity  (hypothesis 2a) cluster the REFERENCE image with the same tau; fraction of the
              reference mask covered by clusters that lie >= 80% inside the mask
              (= the object still forms "clean" clusters at this granularity)
  stability   (hypothesis 2b) IoU between the target predictions at neighbouring taus
              (computed in the analysis from the stored masks' pairwise IoUs)
Usage (insid3/, env insid3-ref): python tools/gran_diag.py <out.json> [n_per_job]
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
from utils.clustering import scipy_multi_cut

out, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 250
TAUS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
JOBS = [('coco', 0), ('coco', 1), ('lvis', 0)]
enc = _build_encoder('large').cuda().eval()
m = INSID3(encoder=enc, resize_to_orig_size=False, fast_ops=True, cluster_method='scipy',
           self_support=0.5, ss_max_ref_drop=0.10)


@torch.no_grad()
def ref_purity(ref_img, ref_mask):
    x = m._transform(ref_img)[None].cuda() if not torch.is_tensor(ref_img) else \
        F.interpolate(ref_img.reshape(1, *ref_img.shape[-3:]).cuda().float(), size=(1024, 1024), mode='bilinear', align_corners=False)
    f = F.normalize(m._extract_features(x[None]).float(), dim=2)[0, 0]        # (C, h, w)
    C, h, w = f.shape
    rm = ref_mask if torch.is_tensor(ref_mask) else torch.from_numpy(np.array(ref_mask) > 0)
    mk = F.adaptive_avg_pool2d(rm[None, None].float().cuda(), (h, w))[0, 0].reshape(-1)
    res = {}
    for t, lab in zip(TAUS, scipy_multi_cut(f.reshape(C, -1).T, TAUS)):
        K = int(lab.max()) + 1
        inside = torch.zeros(K, device=mk.device).index_add_(0, lab, mk) / torch.bincount(lab, minlength=K).float()
        pure = inside[lab] >= 0.8
        res[t] = float((mk * pure).sum() / mk.sum().clamp(min=1e-6))
    return res


rows, t0 = [], time.time()
with torch.no_grad():
    for ds_name, fold in JOBS:
        np.random.seed(0); random.seed(0); torch.manual_seed(0)
        ds = build_dataset(ds_name, SimpleNamespace(data_root='data_ref', fold=fold, shots=1, coco_split='trn'))
        for i in range(min(n, len(ds))):
            b = ds[i]
            masks = {}
            for t in TAUS:
                m.tau = t
                m.set_reference(b['ref_imgs'][0], b['ref_masks'][0]); m.set_target(b['tgt_img'])
                masks[t] = m.segment()
            m.tau = 0.6
            shape = masks[0.6].shape
            gt = F.interpolate(b['tgt_mask'][None, None].float(), size=shape, mode='nearest')[0, 0].cuda() > 0.5
            rec = dict(ds=ds_name, fold=fold, ep=i, cls=int(b['class_id']), gt_area=float(gt.float().mean()),
                       purity={str(k): v for k, v in ref_purity(b['ref_imgs'][0], b['ref_masks'][0]).items()})
            for t, mk in masks.items():
                rec[f'i_{t}'] = float((mk & gt).sum()); rec[f'u_{t}'] = float((mk | gt).sum())
                rec[f'a_{t}'] = float(mk.float().mean())
            rec['pair_iou'] = {f'{a}_{c}': (float((masks[a] & masks[c]).sum()) / max(float((masks[a] | masks[c]).sum()), 1.0))
                               for a in TAUS for c in TAUS if a < c}
            rows.append(rec)
            if len(rows) % 25 == 0:
                print(f'{len(rows)} episodes ({time.time() - t0:.0f}s)', flush=True)
                json.dump(rows, open(out, 'w'))
json.dump(rows, open(out, 'w'))
print('done', len(rows))
