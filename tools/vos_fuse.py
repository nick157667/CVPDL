"""Temporal fusion for training-free VOS on DAVIS 2017 (fixes flicker + object overlap).

Inputs: raw per-object INSID3 masks (frame-0 reference, no location prior) saved by
  tools/vos_insid3.py --save-masks DIR   (layout DIR/<video>/<obj>/<frame>.png)

Per frame t, all objects are segmented JOINTLY into one label map:
  1. Label propagation (CRW / DINO protocol) on frozen DINOv3 patch features:
     context = frame 0 (ground truth) + the previous n predicted frames; each target patch
     takes its top-k most similar context patches within a spatial radius r and averages
     their (background + objects) labels with softmax(sim / temp) weights.
  2. INSID3 term: the raw per-object masks, each filtered by the location prior w.r.t. that
     object's region in the previous fused label map (--loc pixels, taxicab, as before).
  3. Score = w * INSID3 + (1 - w) * propagation; label = argmax over {background, objects}
     -> every pixel belongs to exactly one object (no overlap).
Modes:
  --mode indep   reproduce the old behaviour (independent per-object masks + location prior,
                 overlaps allowed) and score it with the same metric code
  --mode fuse    the fusion above. w = 1 -> INSID3 only, overlaps resolved by propagation;
                 w = 0 -> propagation only.
Several values per hyper-parameter -> every combination is evaluated in one pass
(features are extracted once per video). Metric: official DAVIS J, F, J&F
(tools/davis_metrics.py, first/last frames excluded).

Usage (insid3/, env insid3-ref):
  python tools/vos_fuse.py --split train --videos 15 --raw output/vos/v2/raw_gate_train \
      --w 0.5 1 --topk 5 10 --ctx 7 --radius 12 --temp 0.1 --loc 80 --out o.json
"""
import argparse, itertools, json, os, sys, time
sys.path.insert(0, '.')
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

from davis_metrics import eval_sequence

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='data_ref/DAVIS/DAVIS')
ap.add_argument('--split', default='val', choices=['train', 'val'])
ap.add_argument('--videos', type=int, default=0)
ap.add_argument('--raw', required=True)
ap.add_argument('--mode', default='fuse', choices=['fuse', 'indep'])
ap.add_argument('--w', type=float, nargs='+', default=[0.5])
ap.add_argument('--topk', type=int, nargs='+', default=[7])
ap.add_argument('--ctx', type=int, nargs='+', default=[7])
ap.add_argument('--radius', type=int, nargs='+', default=[12])
ap.add_argument('--temp', type=float, nargs='+', default=[0.1])
ap.add_argument('--loc', type=int, nargs='+', default=[80])
ap.add_argument('--debias', action='store_true', help='use positionally debiased features')
ap.add_argument('--short-side', type=int, default=0,
                help='propagation features at this short side, aspect ratio kept (DINOv3 protocol, '
                     'e.g. 960); 0 = INSID3 square 1024x1024 input')
ap.add_argument('--out', required=True)
ap.add_argument('--save', default='', help='save label maps (single config only)')
args = ap.parse_args()

torch.manual_seed(0); np.random.seed(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

configs = [dict(zip(['w', 'topk', 'ctx', 'radius', 'temp', 'loc'], c)) for c in
           itertools.product(args.w, args.topk, args.ctx, args.radius, args.temp, args.loc)]
if args.mode == 'indep':
    configs = [dict(loc=l) for l in args.loc]
tag = lambda c: ','.join(f'{k}={v}' for k, v in c.items())
assert not args.save or len(configs) == 1

model = None
if args.mode == 'fuse':
    from models import build_insid3
    model = build_insid3(cluster_method='scipy', fast_ops=True).eval()

PALETTE = Image.open(os.path.join(args.root, 'Annotations/480p/bear/00000.png')).getpalette() \
    if os.path.exists(os.path.join(args.root, 'Annotations/480p/bear/00000.png')) else None


def near(prev: np.ndarray, r: int) -> np.ndarray:
    """prev dilated by r px (taxicab = ndimage.binary_dilation(iterations=r))."""
    return ndimage.distance_transform_cdt(~prev, metric='taxicab') <= r


def location_prior(pred, prev, r):
    if r <= 0 or not prev.any() or not pred.any():
        return pred
    nb = near(prev, r)
    lab, n = ndimage.label(pred)
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[nb & pred])] = True
    keep[0] = False
    out = keep[lab]
    return out if out.any() else pred


@torch.no_grad()
def frame_features(imgs):
    out = []
    tf = model._transform
    if args.short_side:
        from torchvision import transforms as T_
        W0, H0 = imgs[0].size
        s = args.short_side / min(H0, W0)
        size = (max(16, round(H0 * s / 16) * 16), max(16, round(W0 * s / 16) * 16))
        tf = T_.Compose([T_.Resize(size), T_.ToTensor(),
                         T_.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    for i in range(0, len(imgs), 4):
        x = torch.stack([tf(im) for im in imgs[i:i + 4]]).unsqueeze(0).cuda()
        f = F.normalize(model._extract_features(x).float(), dim=2)       # (1, B, C, h, w)
        if args.debias:
            f = model._debias_features(f)
        out.append(f[0])
    f = torch.cat(out)                                                    # (T, C, h, w)
    T, C, h, w = f.shape
    return f.reshape(T, C, h * w).permute(0, 2, 1).half().contiguous(), h, w   # (T, N, C)


def to_patch(onehot: torch.Tensor, h, w):
    """(K+1, H, W) float -> (N, K+1) area-averaged at patch resolution."""
    return F.adaptive_avg_pool2d(onehot[None], (h, w))[0].reshape(onehot.shape[0], -1).T


_nb_cache = {}
def neighbourhood(h, w, r):
    if (h, w, r) not in _nb_cache:
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        p = torch.stack([yy.flatten(), xx.flatten()], 1).float()
        _nb_cache[(h, w, r)] = (torch.cdist(p, p) <= r).cuda()
    return _nb_cache[(h, w, r)]


@torch.no_grad()
def run_fuse(cfg, feats, h, w, gts, raws, objs, H, W):
    K = len(objs)
    ids = np.array([0] + objs)
    g0 = gts[0].copy(); g0[g0 == 255] = 0
    lab0 = torch.from_numpy(np.searchsorted(ids, np.where(np.isin(g0, ids), g0, 0))).cuda()
    labels = [lab0]
    ctx_lab = [to_patch(F.one_hot(lab0, K + 1).permute(2, 0, 1).float(), h, w)]
    nb = neighbourhood(h, w, cfg['radius']) if cfg['radius'] > 0 else None
    out_maps = [ids[lab0.cpu().numpy()]]
    for t in range(1, len(gts)):
        ctx = [0] + list(range(max(1, t - cfg['ctx']), t))
        CF = feats[ctx].reshape(-1, feats.shape[-1])                       # (M*N, C)
        CL = torch.cat([ctx_lab[i] for i in ctx])                          # (M*N, K+1)
        prop = []
        for a in range(0, feats.shape[1], 2048):                          # chunk target patches
            sim = (feats[t, a:a + 2048] @ CF.T).float()                    # (n, M*N)
            if nb is not None:
                sim = sim.masked_fill(~nb[a:a + 2048].repeat(1, len(ctx)), -1e4)
            val, idx = sim.topk(cfg['topk'], dim=1)
            wt = torch.softmax(val / cfg['temp'], dim=1)
            prop.append((wt[..., None] * CL[idx]).sum(1))
            del sim
        prop = torch.cat(prop)                                             # (N, K+1)
        prop = F.interpolate(prop.T.reshape(1, K + 1, h, w), size=(H, W), mode='bilinear',
                             align_corners=False)[0]
        prev = labels[-1].cpu().numpy()
        ins = np.zeros((K + 1, H, W), np.float32)
        for k, o in enumerate(objs, 1):
            ins[k] = location_prior(raws[o][t], prev == k, cfg['loc'])
        ins[0] = 1 - ins[1:].max(0)
        ins = torch.from_numpy(ins).cuda()
        s = ins + 1e-3 * prop if cfg['w'] >= 1 else cfg['w'] * ins + (1 - cfg['w']) * prop
        lab = s.argmax(0)
        labels.append(lab)
        ctx_lab.append(to_patch(F.one_hot(lab, K + 1).permute(2, 0, 1).float(), h, w))
        out_maps.append(ids[lab.cpu().numpy()])
    return out_maps


def run_indep(cfg, gts, raws, objs):
    per = {}
    for o in objs:
        prev, seq = gts[0] == o, [gts[0] == o]
        for t in range(1, len(gts)):
            p = location_prior(raws[o][t], prev, cfg['loc'])
            seq.append(p)
            if p.any():
                prev = p
        per[o] = seq
    return per


seqs = open(os.path.join(args.root, f'ImageSets/2017/{args.split}.txt')).read().split()
if args.videos:
    seqs = seqs[:args.videos]
res = json.load(open(args.out))['results'] if os.path.exists(args.out) else {}
t0 = time.time()
for si, seq in enumerate(seqs):
    if all(any(k.startswith(seq + '/') for k in res.get(tag(c), {})) for c in configs):
        continue
    img_dir = os.path.join(args.root, 'JPEGImages/480p', seq)
    ann_dir = os.path.join(args.root, 'Annotations/480p', seq)
    frames = sorted(f[:-4] for f in os.listdir(img_dir) if f.endswith('.jpg'))
    gts = [np.array(Image.open(os.path.join(ann_dir, f + '.png'))) for f in frames]
    objs = [int(o) for o in np.unique(gts[0]) if o not in (0, 255)]
    H, W = gts[0].shape
    raws = {o: [gts[0] == o] + [np.array(Image.open(os.path.join(args.raw, seq, str(o), f + '.png'))) > 127
                                for f in frames[1:]] for o in objs}
    if args.mode == 'fuse':
        imgs = [Image.open(os.path.join(img_dir, f + '.jpg')).convert('RGB') for f in frames]
        feats, h, w = frame_features(imgs)
    for c in configs:
        if args.mode == 'fuse':
            maps = run_fuse(c, feats, h, w, gts, raws, objs, H, W)
            sc = eval_sequence(gts, maps, objs)
            if args.save:
                d = os.path.join(args.save, seq); os.makedirs(d, exist_ok=True)
                for f, m in zip(frames, maps):
                    im = Image.fromarray(m.astype(np.uint8), 'P')
                    if PALETTE: im.putpalette(PALETTE)
                    im.save(os.path.join(d, f + '.png'))
        else:
            sc = eval_sequence(gts, None, objs, per_object_preds=run_indep(c, gts, raws, objs))
        r = res.setdefault(tag(c), {})
        for o, (j, f_) in sc.items():
            r[f'{seq}/{o}'] = [j, f_]
    summ = {}
    for k, r in res.items():
        J = np.mean([v[0] for v in r.values()]); Fm = np.mean([v[1] for v in r.values()])
        summ[k] = dict(J=100 * J, F=100 * Fm, JF=100 * (J + Fm) / 2, n=len(r))
    json.dump({'args': vars(args), 'summary': summ, 'results': res}, open(args.out, 'w'), indent=1)
    best = max(summ.items(), key=lambda x: x[1]['JF'])
    print(f'[{si + 1}/{len(seqs)}] {seq} ({time.time() - t0:.0f}s)  best so far {best[0]}: '
          f'J&F {best[1]["JF"]:.1f}', flush=True)
for k, v in sorted(summ.items(), key=lambda x: -x[1]['JF']):
    print(f'J&F {v["JF"]:.1f}  J {v["J"]:.1f}  F {v["F"]:.1f}  ({v["n"]} obj)  {k}')
