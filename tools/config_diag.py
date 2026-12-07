"""Generic training-split comparison of several INSID3 configurations (creative loop).

Runs every configuration on the SAME episodes of COCO-20i trn f0/f1 and LVIS trn f0 (no CRF)
and reports the benchmark metric (class-level mIoU per group). Rule/parameter choices should
be made on COCO trn f0 and read off on the other two groups (held out).

Set PAIRS=1 to also store the pairwise IoU between the configurations' predictions.
Usage (insid3/, env insid3-ref):
  python tools/config_diag.py <out.json> <n_per_group> '<json dict name -> INSID3 kwargs>'
e.g.
  python tools/config_diag.py o.json 250 '{"base": {"self_support":0.5,"ss_max_ref_drop":0.1},
                                          "x": {"self_support":0.5,"ss_max_ref_drop":0.1,"fisher_alpha":1}}'
"""
import json, os, random, sys, time
sys.path.insert(0, '.')
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from datasets import build_dataset
from models import _build_encoder
from models.insid3 import INSID3

class LetterboxINSID3(INSID3):
    """[Ours, round 9] Aspect-preserving input: resize the long side to image_size and pad the
    short side (zeros after normalisation = mean colour) instead of squashing to a square.
    segment() returns the prediction mapped back to the usual squashed square frame, so the
    evaluation is unchanged."""
    _norm = None

    def _box(self, x, fill=0.0):            # x: (C, H, W) float tensor
        S_ = self.image_size; H, W = x.shape[-2:]; r = S_ / max(H, W)
        h, w = max(1, round(H * r)), max(1, round(W * r))
        y = F.interpolate(x[None].float(), size=(h, w), mode='bilinear' if fill == 0.0 and x.shape[0] == 3 else 'nearest')[0]
        out = torch.full((x.shape[0], S_, S_), fill, dtype=y.dtype)
        t, l = (S_ - h) // 2, (S_ - w) // 2
        out[:, t:t + h, l:l + w] = y
        return out, (t, l, h, w)

    def _img(self, im):
        from torchvision.transforms.functional import to_tensor, normalize
        x = im if torch.is_tensor(im) else to_tensor(im.convert('RGB'))
        x = normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) if not torch.is_tensor(im) else x
        return self._box(x)

    def set_reference(self, image, mask=None):
        x, _ = self._img(image)
        m = mask if torch.is_tensor(mask) else torch.from_numpy(np.array(mask))
        mb, _ = self._box((m > 0).float().reshape(1, *m.shape[-2:]))
        super().set_reference(x[None], mb[0] > 0.5)

    def set_target(self, image):
        x, self._valid = self._img(image)
        super().set_target(x[None])

    def segment(self):
        p = super().segment()
        t, l, h, w = self._valid
        S_ = self.image_size
        p = F.interpolate(p[None, None].float(), size=(S_, S_), mode='nearest')[0, 0][t:t + h, l:l + w]
        return F.interpolate(p[None, None], size=(S_, S_), mode='nearest')[0, 0] > 0.5


class RefZoomINSID3(INSID3):
    """[Ours, round 13] Reference zoom: if the reference object covers < ref_zoom_area of the image,
    also add a crop around it (bbox enlarged x3, >= 1/4 of the image side) as a second shot, so the
    prototype is built from more patches."""
    ref_zoom_area = 0.05

    def set_reference(self, image, mask=None):
        super().set_reference(image, mask)
        m = (mask if torch.is_tensor(mask) else torch.from_numpy(np.array(mask))).reshape(*np.array(mask).shape[-2:] if not torch.is_tensor(mask) else mask.shape[-2:]) > 0
        if m.float().mean() >= self.ref_zoom_area or m.sum() == 0:
            return
        from PIL import Image as _I
        im = image if not torch.is_tensor(image) else None
        if im is None:
            return
        H, W = m.shape
        ys, xs = torch.nonzero(m, as_tuple=True)
        cy, cx = (ys.min() + ys.max()).item() / 2, (xs.min() + xs.max()).item() / 2
        side = max(3 * max(ys.max().item() - ys.min().item() + 1, xs.max().item() - xs.min().item() + 1), min(H, W) // 4)
        side = min(side, min(H, W))
        t = int(min(max(cy - side / 2, 0), H - side)); l = int(min(max(cx - side / 2, 0), W - side))
        crop = im.crop((l, t, l + side, t + side))
        mc = _I.fromarray((m[t:t + side, l:l + side].numpy() * 255).astype(np.uint8))
        super().set_reference(crop, mc)


class IntraPropINSID3(INSID3):
    """[Ours, round 16] Intra-image label propagation: from the final prediction, take confident
    foreground patches (>= 90% covered, 1-patch erosion) and confident background patches (>= 3
    patches away from the prediction) as labelled seeds; every patch of the TARGET takes a
    softmax(sim/temp)-weighted vote of its top-k most similar seeds (DINOv3 features).
    Output = (w * vote + (1 - w) * prediction) > 0.5."""
    prop_w = 1.0; prop_k = 20; prop_temp = 0.1

    def _extract_features(self, imgs):
        f = super()._extract_features(imgs)
        self._last_tgt = F.normalize(f[0, -1].float(), dim=0)          # (C, h, w)
        return f

    def segment(self):
        from scipy.ndimage import binary_erosion, distance_transform_edt
        p = super().segment()
        f = self._last_tgt; C, h, w = f.shape
        frac = F.adaptive_avg_pool2d(p[None, None].float(), (h, w))[0, 0].cpu().numpy()
        fg = binary_erosion(frac >= 0.9, iterations=1)
        bg = distance_transform_edt(frac < 0.05) >= 3
        if fg.sum() < 3 or bg.sum() < 3:
            return p
        X = f.reshape(C, -1)
        seeds = torch.from_numpy(np.flatnonzero(fg | bg)).to(X.device)
        lab = torch.from_numpy(fg.reshape(-1)[seeds.cpu().numpy()].astype(np.float32)).to(X.device)
        s = X.T @ X[:, seeds]                                              # (hw, n_seeds)
        v, i = s.topk(min(self.prop_k, len(seeds)), dim=1)
        vote = (torch.softmax(v / self.prop_temp, 1) * lab[i]).sum(1).reshape(1, 1, h, w)
        vote = F.interpolate(vote, size=p.shape, mode='bilinear', align_corners=False)[0, 0]
        return (self.prop_w * vote + (1 - self.prop_w) * p.float()) > 0.5


class ZoomINSID3(INSID3):
    """[Ours, round 20] Target zoom-in for small predictions, after SAHI (slicing-aided inference for
    small objects in aerial detection, Akyon et al. ICIP'22) and coarse-to-fine cascades in medical
    segmentation: if the prediction covers < zoom_area of the image, crop a box around it (bbox
    enlarged x zoom_factor, same aspect as the image, at least 1/4 of each side), segment the crop
    again at full input resolution with the same reference, and paste the result back
    (zoom_merge='replace': crop result replaces the inside of the box; 'union': OR with the first)."""
    zoom_area = 0.02; zoom_factor = 3.0; zoom_merge = 'replace'

    def set_target(self, image):
        super().set_target(image)
        self._pil_tgt = image

    def segment(self):
        refs = (self._ref_images, self._ref_masks, self._orig_ref_size)
        p = super().segment()
        a = float(p.float().mean())
        self.last_zoom = False
        if a == 0 or a >= self.zoom_area or not hasattr(self._pil_tgt, 'crop'):
            return p
        S_ = p.shape[0]; W, H = self._pil_tgt.size
        ys, xs = torch.nonzero(p, as_tuple=True)
        fy = (ys.max() - ys.min() + 1).item() / S_; fx = (xs.max() - xs.min() + 1).item() / S_
        frac = min(1.0, max(0.25, self.zoom_factor * max(fy, fx)))
        if frac >= 0.8:
            return p
        cy = (ys.min() + ys.max() + 1).item() / 2 / S_; cx = (xs.min() + xs.max() + 1).item() / 2 / S_
        t = min(max(cy - frac / 2, 0.0), 1.0 - frac); l = min(max(cx - frac / 2, 0.0), 1.0 - frac)
        crop = self._pil_tgt.crop((round(l * W), round(t * H), round((l + frac) * W), round((t + frac) * H)))
        self._ref_images, self._ref_masks, self._orig_ref_size = refs
        INSID3.set_target(self, crop)
        pz = super().segment()
        T, L, HH = round(t * S_), round(l * S_), max(1, round(frac * S_))
        HH = min(HH, S_ - T); WW = min(max(1, round(frac * S_)), S_ - L)
        pz = F.interpolate(pz[None, None].float(), size=(HH, WW), mode='bilinear', align_corners=False)[0, 0] > 0.5
        out = p.clone()
        if self.zoom_merge == 'union':
            out[T:T + HH, L:L + WW] |= pz
        else:
            out[T:T + HH, L:L + WW] = pz
        self.last_zoom = True
        return out


class RescoreINSID3(INSID3):
    """[Ours, round 24] N-best rescoring, borrowed from speech recognition / machine translation: a
    first pass produces several complete hypotheses, a second, different model re-ranks them.
    Hypotheses = the full predictions grown from the 1st..rescore_n-th most similar seed cluster
    (seed_rank hook; tau selection and self-support run as usual for each). Second pass = OBJECT-level
    similarity: the DINOv3 CLS embedding of the masked crop of each hypothesis (background set to the
    mean colour) vs that of the reference object, instead of the patch-level prototypes the seed
    choice used. Switch away from the first hypothesis only if another beats it by rescore_margin.
    last_cands = [(score, mask)] for offline analysis."""
    rescore_n = 3; rescore_margin = 0.0; rescore_size = 224; rescore_pad = 0.1

    @torch.no_grad()
    def _cls(self, img, mask):                # img (3, S, S) normalised, mask (S, S) bool
        ys, xs = torch.nonzero(mask, as_tuple=True)
        S_ = mask.shape[-1]
        y0, y1, x0, x1 = ys.min().item(), ys.max().item() + 1, xs.min().item(), xs.max().item() + 1
        py, px = round(self.rescore_pad * (y1 - y0)), round(self.rescore_pad * (x1 - x0))
        y0, y1, x0, x1 = max(0, y0 - py), min(S_, y1 + py), max(0, x0 - px), min(S_, x1 + px)
        x = (img[:, y0:y1, x0:x1] * mask[y0:y1, x0:x1].to(img.dtype))[None]
        x = F.interpolate(x.float(), size=(self.rescore_size, self.rescore_size), mode='bilinear', align_corners=False)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            e = self.encoder(x)
        return F.normalize(e.float().reshape(-1), dim=0)

    def segment(self):
        saved = (self._ref_images, self._ref_masks, self._orig_ref_size, self._tgt_image, self._orig_tgt_size)
        cands = []
        for r in range(self.rescore_n):
            self._ref_images, self._ref_masks, self._orig_ref_size, self._tgt_image, self._orig_tgt_size = saved
            self.seed_rank = r
            p = INSID3.segment(self)
            if not any(torch.equal(p, c) for c in cands):
                cands.append(p)
        self.seed_rank = 0
        rm = saved[1][0].reshape(saved[1].shape[-2:]) > 0.5
        ref_e = self._cls(saved[0][0], rm) if rm.any() else None
        sc = [float(ref_e @ self._cls(saved[3][0], c)) if (ref_e is not None and c.any()) else -1.0 for c in cands]
        j = int(np.argmax(sc))
        best = j if sc[j] > sc[0] + self.rescore_margin else 0
        self.last_cands = list(zip(sc, cands))
        return cands[best]


class SplitINSID3(INSID3):
    """[Ours, round 25] Split test, borrowed from statistics (X-means / G-means decide whether one
    cluster should be two): over-segmentation merges the target with an adjacent, related object
    (knife + fork), and a target-side prototype separates the two far better than the reference
    prototype (AUROC 0.93 vs 0.78 on COCO trn f0). So after the normal prediction, 2-means inside the
    predicted patches (seeded by the patches most / least similar to the reference prototype); the
    split is only a candidate. The prediction is returned unchanged; last_split = (sep, dsim, ratio,
    keep) is stored so the rule (split if the two halves are far apart, sep < s, and differ in
    reference similarity, dsim > d) is chosen offline on COCO trn f0 and read off on held-out."""

    def segment(self):
        ri, rmk, ti = self._ref_images, self._ref_masks, self._tgt_image
        p = INSID3.segment(self)
        self.last_split = None
        fd = self._debias_features(F.normalize(self._extract_features(torch.cat([ri[:1], ti], 0).unsqueeze(0)).float(), dim=2))
        C, h, w = fd.shape[2:]
        pr = (F.interpolate(p[None, None].float(), size=(h, w), mode='area')[0, 0] > 0.5).reshape(-1)
        rm = (F.interpolate(rmk[:1][None].float(), size=(h, w), mode='area')[0, 0] > 0.5).reshape(-1)
        if rm.sum() < 2 or pr.sum() < 4:
            return p
        fr, ft = fd[0, 0].reshape(C, -1), fd[0, 1].reshape(C, -1)
        rp = F.normalize(fr[:, rm].mean(1), dim=0)
        coh_r = float((rp @ fr[:, rm]).mean())
        pf = ft[:, pr]; pp = F.normalize(pf.mean(1), dim=0)
        ratio = float((pp @ pf).mean()) / max(coh_r, 1e-6)
        s = rp @ pf
        cA, cB = pf[:, s.argmax()], pf[:, s.argmin()]
        for _ in range(10):
            a_ = (cA @ pf) >= (cB @ pf)
            if a_.all() or (~a_).all():
                break
            cA, cB = F.normalize(pf[:, a_].mean(1), dim=0), F.normalize(pf[:, ~a_].mean(1), dim=0)
        A = ((cA @ ft) >= (cB @ ft)).reshape(1, 1, h, w).float()
        keep = p & (F.interpolate(A, size=p.shape, mode='nearest')[0, 0] > 0.5)
        self.last_split = (float(cA @ cB), float(rp @ cA - rp @ cB), ratio, keep)
        return p


out, n, cfgs = sys.argv[1], int(sys.argv[2]), json.loads(sys.argv[3])
JOBS = [('coco', 0), ('coco', 1), ('lvis', 0)]
if os.environ.get('CD_JOBS'):   # e.g. CD_JOBS=coco:2,coco:3,lvis:1 (extra held-out training groups)
    JOBS = [(j.split(':')[0], int(j.split(':')[1])) for j in os.environ['CD_JOBS'].split(',')]
enc = _build_encoder('large').cuda().eval()
models = {}
for k, v in cfgs.items():   # keys starting with 'attr_' are set as attributes after construction
    cls_ = LetterboxINSID3 if v.get('attr_letterbox') else RefZoomINSID3 if v.get('attr_ref_zoom') else \
        IntraPropINSID3 if v.get('attr_prop_w') is not None else \
        ZoomINSID3 if v.get('attr_zoom_area') is not None else \
        RescoreINSID3 if v.get('attr_rescore_n') is not None else \
        SplitINSID3 if v.get('attr_split') else INSID3
    models[k] = cls_(encoder=enc, resize_to_orig_size=False, fast_ops=True, cluster_method='scipy',
                       **{a: b for a, b in v.items() if not a.startswith('attr_')})
    for a, b in v.items():
        if a.startswith('attr_'):
            setattr(models[k], a[5:], b)
rows = json.load(open(out)) if os.path.exists(out) else []
done = {(r['ds'], r['fold'], r['ep']) for r in rows}
t0 = time.time()
with torch.no_grad():
    for ds_name, fold in JOBS:
        np.random.seed(0); random.seed(0); torch.manual_seed(0)
        ds = build_dataset(ds_name, SimpleNamespace(data_root='data_ref', fold=fold, shots=1, coco_split='trn'))
        for i in range(min(n, len(ds))):
            b = ds[i]                                   # always draw, keeps the episode sequence fixed
            if (ds_name, fold, i) in done:
                continue
            rec = dict(ds=ds_name, fold=fold, ep=i, cls=int(b['class_id']))
            gt = None
            preds = {}
            for k, m in models.items():
                m.set_reference(b['ref_imgs'][0], b['ref_masks'][0]); m.set_target(b['tgt_img'])
                p = m.segment()
                if gt is None:
                    gt = F.interpolate(b['tgt_mask'][None, None].float(), size=p.shape, mode='nearest')[0, 0].cuda() > 0.5
                    rec['gt_area'] = float(gt.float().mean())
                rec[f'i_{k}'] = float((p & gt).sum()); rec[f'u_{k}'] = float((p | gt).sum())
                rec[f'a_{k}'] = float(p.float().mean())
                if os.environ.get('PAIRS'):
                    preds[k] = p
                if getattr(m, 'last_tau', None) is not None:
                    rec[f'tau_{k}'] = m.last_tau
                if getattr(m, 'last_stab', None) is not None:
                    rec[f'stab_{k}'] = m.last_stab
                if getattr(m, 'last_zoom', None) is not None:
                    rec[f'zoom_{k}'] = m.last_zoom
                if getattr(m, 'last_cands', None) is not None:   # [round 24] every hypothesis: score, I, U
                    rec[f'cand_{k}'] = [[sc_, float((c_ & gt).sum()), float((c_ | gt).sum())] for sc_, c_ in m.last_cands]
                if len(getattr(m, 'last_split', None) or ()) == 4:   # [round 25] sep, dsim, ratio, I and U of the split
                    sp_ = m.last_split
                    rec[f'split_{k}'] = [sp_[0], sp_[1], sp_[2], float((sp_[3] & gt).sum()), float((sp_[3] | gt).sum())]
            if preds:   # pairwise IoU between configurations (for offline stability rules)
                ks = list(preds)
                rec['pair'] = {f'{a}|{c}': float((preds[a] & preds[c]).sum()) / max(float((preds[a] | preds[c]).sum()), 1.0)
                               for x, a in enumerate(ks) for c in ks[x + 1:]}
            rows.append(rec)
            if len(rows) % 50 == 0:
                print(f'{len(rows)} episodes ({time.time() - t0:.0f}s)', flush=True)
                json.dump(rows, open(out, 'w'))
json.dump(rows, open(out, 'w'))

by = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0.0, 0.0])))
for r in rows:
    for k in cfgs:
        a = by[k][(r['ds'], r['fold'])][r['cls']]
        a[0] += r[f'i_{k}']; a[1] += r[f'u_{k}']
groups = sorted({(r['ds'], r['fold']) for r in rows})
print(f'{"config":28s}' + ''.join(f'{g[0][:4]}{g[1]:>5}' for g in groups) + '  held-out')
for k in cfgs:
    p = {g: 100 * np.mean([i / u if u else 1.0 for i, u in by[k][g].values()]) for g in groups}
    print(f'{k:28s}' + ''.join(f'{p[g]:9.1f}' for g in groups) + f'{np.mean([p[g] for g in groups[1:]]):10.1f}')
