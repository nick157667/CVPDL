"""[Ours, diagnostic] Do better support sets look more like the query video?

For every MiniVSPW val query (folds 0-2) and every support seed (42 / 43 / 44, from fsvos_minivspw.py runs),
measures in DINOv3 feature space (same encoder + positional debiasing as INSID3):
  sim_gt   cosine between the supports' object prototype and the query's object prototype
           (query prototype from ground-truth masks of 8 query frames; explanatory only)
  sim_free label-free: mean over 8 query frames of the top-1% patch similarity to the supports' prototype
  sb       label-free: pass-1 mean stability x back-projection over all frames (already saved)
Writes output/vid_cs/support_sim.json; analysis in video_report/support_sim_analysis.py.
"""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.insid3 import INSID3
from models import _build_encoder
from utils.data import load_image, load_mask, downsample_mask

ROOT, LISTS = 'data_ref/VSPW_480p/data', 'data_ref/VSPW_lists/nminivspw_pascal'
RUNS = {42: 'output/fsvos/val{f}_tsel', 43: 'output/fsvos/val{f}_tsel_s43', 44: 'output/fsvos/val{f}_tsel_s44'}
NQ = 8
enc = _build_encoder('large').cuda().eval()
model = INSID3(encoder=enc, resize_to_orig_size=False, fast_ops=True, cluster_method='scipy')
cache = {}


def feat(v, s):
    k = f'{v}/{s}'
    if k not in cache:
        x, _ = load_image(Image.open(f'{ROOT}/{v}/origin/{s}.jpg').convert('RGB'), model._transform, 'cuda')
        f = F.normalize(model._extract_features(x[None]).float(), dim=2)
        cache[k] = model._debias_features(f)[0, 0]           # C h w
    return cache[k]


def mask_lr(v, s, c, hw):
    a = np.array(Image.open(f'{ROOT}/{v}/mask/{s}.png')) == c
    if not a.any():
        return torch.zeros(hw, dtype=torch.bool, device='cuda')
    m = Image.fromarray((a * 255).astype(np.uint8))
    return downsample_mask(load_mask(m, model.image_size, 'cuda')[None].float(), *hw)


def proto(f, m):
    return F.normalize(f[:, m].mean(1), dim=0) if m.any() else None


out = {}
with torch.no_grad():
    for fold in (0, 1, 2):
        res = {s: json.load(open(RUNS[s].format(f=fold) + '/results.json')) for s in RUNS}
        for key in res[42]:
            c, q = int(key.split('/')[0]), key.split('/')[1]
            z = np.load(RUNS[42].format(f=fold) + f'/masks/{c}_{q}.npz')
            frames = [str(x)[:-4] if str(x).endswith('.jpg') else str(x) for x in z['frames']]
            qf = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, min(NQ, len(frames)))]
            qfe = [feat(q, s) for s in qf]
            hw = qfe[0].shape[1:]
            qp = [proto(f, mask_lr(q, s, c, hw)) for f, s in zip(qfe, qf)]
            qproto = F.normalize(torch.stack([p for p in qp if p is not None]).mean(0), dim=0) if any(p is not None for p in qp) else None
            for seed in RUNS:
                r = res[seed][key]
                ps = [proto(feat(*sp.split('/')), mask_lr(*sp.split('/'), c, hw)) for sp in r['support']]
                ps = [p for p in ps if p is not None]
                sproto = F.normalize(torch.stack(ps).mean(0), dim=0)
                sim_gt = float(sproto @ qproto) if qproto is not None else None
                sims = [torch.quantile((sproto @ f.flatten(1)), 0.99).item() for f in qfe]
                zz = np.load(RUNS[seed].format(f=fold) + f'/masks/{c}_{q}.npz')
                out[f'{fold}|{key}|{seed}'] = dict(sim_gt=sim_gt, sim_free=float(np.mean(sims)),
                                                   sb=float(np.mean(zz['stab'] * zz['back'])), support=r['support'])
            print(fold, key, {s: round(out[f'{fold}|{key}|{s}']['sim_gt'] or 0, 3) for s in RUNS}, flush=True)
            if len(cache) > 600:              # 16 MB per cached feature map
                cache.clear(); torch.cuda.empty_cache()
json.dump(out, open('output/vid_cs/support_sim.json', 'w'))
print('done', len(out))
