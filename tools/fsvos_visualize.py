"""GIFs / frame strips for the final FSVOS method on MiniVSPW (label propagation from the 5 most
stable pass-1 frames), next to the per-frame INSID3 pass 1 and the ground truth.

Step 0 (score):  python tools/fsvos_visualize.py score --split test           -> output/fsvos/pervideo_test.json
Step 1 (pick):   python tools/fsvos_visualize.py pick  --split test           -> biggest wins / losses vs original INSID3
Step 2 (render): python tools/fsvos_visualize.py render --split test --videos 0:57/1191_xxx ... --out DIR
  each --videos item is <fold>:<class>/<video>. Writes, per video:
    DIR/<class name>_<video>.gif        top: the 5 support videos (looping; the frame given to the model is boxed)
                                        bottom: ground truth | original INSID3 | our per-frame (pass 1) | final
    DIR/<class name>_<video>_frames.jpg row 0 = the 5 support frames as given; then 5 evenly spaced query frames,
                                        rows = ground truth / original INSID3 / our per-frame / final
  and DIR/summary.json with the per-video J of the three methods.
Original INSID3 masks come from --base (tools/run_fsvos_test_orig.sh), same seed so the same supports.
The propagation is the same as tools/fsvos_propfuse.py --w 1.0 (k=5, top-20, temperature 0.1),
falling back to the pass-1 mask when no pass-1 frame covers >= 0.2% of the image.
"""
import argparse, json, os, sys
sys.path.insert(0, '.')
import numpy as np
from PIL import Image, ImageDraw, ImageFont

EVAL = (240, 424)
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
ap = argparse.ArgumentParser()
ap.add_argument('mode', choices=['pick', 'render', 'score'])
ap.add_argument('--split', default='test')
ap.add_argument('--root', default='data_ref/VSPW_480p/data')
ap.add_argument('--lists', default='data_ref/VSPW_lists/nminivspw_pascal')
ap.add_argument('--pass1', default='output/fsvos/{split}{fold}_tsel')
ap.add_argument('--base', default='output/fsvos/{split}{fold}_orig', help='original INSID3 per-frame masks')
ap.add_argument('--videos', nargs='*', default=[])
ap.add_argument('--out', default='outputs/report/fsvos')
ap.add_argument('--max-frames', type=int, default=0, help='0 = every frame')
ap.add_argument('--ms', type=int, default=100, help='GIF frame duration')
ap.add_argument('--width', type=int, default=256)
ap.add_argument('--gif-scale', type=float, default=0.8, help='downscale of the whole GIF canvas (file size)')
ap.add_argument('--colors', type=int, default=32, help='GIF palette size (file size)')
a = ap.parse_args()
unpack = lambda z: np.unpackbits(z['m'], axis=-1)[..., :EVAL[1]].astype(bool)


def names(fold):
    return json.load(open(f'{a.lists}/class_{a.split}_{fold}.json'))


if a.mode == 'pick':
    # needs `score` first. Lists videos where the final method beats the original INSID3 the most, and the reverse.
    d = json.load(open(f'output/fsvos/pervideo_{a.split}.json'))
    rows = sorted(((v['J_final'] - v['J_orig'], k, v) for k, v in d.items()), key=lambda r: r[0])
    fmt = lambda r: (f"{r[0]:+6.1f}  {r[1]:42s} {r[2]['class']:20s} n={r[2]['frames']:3d}  orig {r[2]['J_orig']:5.1f}"
                     f"  per-frame {r[2]['J_per_frame']:5.1f}  final {r[2]['J_final']:5.1f}  gt_frames {r[2]['gt_frames']:.2f}")
    print('final << original INSID3'); [print(fmt(r)) for r in rows[:15]]
    print('final >> original INSID3'); [print(fmt(r)) for r in rows[-25:]]
    sys.exit()

import torch
import torch.nn.functional as F
from models import _build_encoder
from models.insid3 import INSID3
from tools.davis_metrics import db_eval_iou

m = INSID3(encoder=_build_encoder('large').cuda().eval(), resize_to_orig_size=False, fast_ops=True)
font = ImageFont.truetype(FONT, 20, index=3)
small = ImageFont.truetype(FONT, 16, index=3)
os.makedirs(a.out, exist_ok=True)


@torch.no_grad()
def feats(paths):
    out = []
    for i in range(0, len(paths), 8):
        x = torch.cat([m._transform(Image.open(p).convert('RGB'))[None] for p in paths[i:i + 8]]).cuda()
        out.append(F.normalize(m._extract_features(x[None])[0].float(), dim=1))
    return torch.cat(out)


@torch.no_grad()
def propagate(f, m1, stab):
    ok = [t for t in np.argsort(-stab) if m1[t].mean() >= 0.002][:5]
    if not ok:
        return m1.copy(), ok
    T, C, h, w = f.shape
    lab = F.interpolate(torch.from_numpy(m1[ok]).float()[:, None].cuda(), size=(h, w), mode='area').reshape(-1)
    ref = f[ok].permute(1, 0, 2, 3).reshape(C, -1)
    out = []
    for t in range(T):
        v, i = (f[t].reshape(C, -1).T @ ref).topk(20, dim=1)
        out.append((torch.softmax(v / 0.1, 1) * lab[i]).sum(1).reshape(1, 1, h, w))
    out = F.interpolate(torch.cat(out), size=EVAL, mode='bilinear', align_corners=False)[:, 0].cpu().numpy()
    return out > 0.5, ok


def overlay(img, mask, color):
    a_ = np.asarray(img).astype(np.float32)
    c = np.array(color, np.float32)
    a_[mask] = 0.45 * a_[mask] + 0.55 * c
    out = Image.fromarray(a_.astype(np.uint8))
    # outline
    e = mask & ~np.pad(mask, 1, mode='edge')[2:, 1:-1] | mask & ~np.pad(mask, 1, mode='edge')[:-2, 1:-1] \
        | mask & ~np.pad(mask, 1, mode='edge')[1:-1, 2:] | mask & ~np.pad(mask, 1, mode='edge')[1:-1, :-2]
    o = np.asarray(out).copy(); o[e] = color
    return Image.fromarray(o)


def fit(img):
    w = a.width
    return img.resize((w, round(img.height * w / img.width)), Image.BILINEAR)


def label(img, text, sub=None, star=False):
    hdr = 30 if sub is None else 50
    canvas = Image.new('RGB', (img.width, img.height + hdr), (255, 255, 255))
    canvas.paste(img, (0, hdr))
    d = ImageDraw.Draw(canvas)
    d.text((6, 2), text, fill=(200, 30, 30) if star else (20, 20, 20), font=font)
    if sub:
        d.text((6, 27), sub, fill=(90, 90, 90), font=small)
    return canvas


if a.mode == 'score':
    # per-video J of pass 1 and of the final method for every video of the 4 folds
    out = {}
    for fold in range(4):
        p1 = a.pass1.format(split=a.split, fold=fold)
        res = json.load(open(f'{p1}/results.json'))
        for n, key in enumerate(res):
            c, q = key.split('/')
            z = np.load(f'{p1}/masks/{c}_{q}.npz')
            m1, stab = unpack(z), z['stab']
            zb = np.load(a.base.format(split=a.split, fold=fold) + f'/masks/{c}_{q}.npz')
            assert list(zb['support']) == list(z['support'])
            m0 = unpack(zb)
            frames = [str(x) for x in z['frames']]
            prop, ok = propagate(feats([f'{a.root}/{q}/origin/{fr}' for fr in frames]), m1, stab)
            gt = np.stack([np.array(Image.open(f'{a.root}/{q}/mask/{fr[:-4]}.png').resize(EVAL[::-1], Image.NEAREST)) == int(c)
                           for fr in frames])
            out[f'{fold}:{key}'] = {'class': names(fold)[c], 'frames': len(frames),
                                   'J_orig': round(100 * float(np.mean([db_eval_iou(gt[t], m0[t]) for t in range(len(frames))])), 1),
                                   'J_per_frame': round(100 * float(np.mean([db_eval_iou(gt[t], m1[t]) for t in range(len(frames))])), 1),
                                   'J_final': round(100 * float(np.mean([db_eval_iou(gt[t], prop[t]) for t in range(len(frames))])), 1),
                                   'gt_frames': round(float(gt.reshape(len(frames), -1).any(1).mean()), 3),
                                   'gt_area': round(float(gt.mean()), 4),
                                   'trusted_stab': round(float(np.mean(stab[ok])), 3) if ok else None}
            if (n + 1) % 50 == 0:
                print(f'fold {fold}: {n + 1}/{len(res)}', flush=True)
    json.dump(out, open(f'output/fsvos/pervideo_{a.split}.json', 'w'), indent=1, ensure_ascii=False)
    sys.exit()

SUP_W = 0  # set per video


def label_small(img, text, sub, hot):
    canvas = Image.new('RGB', (img.width, img.height + 40), (255, 255, 255))
    canvas.paste(img, (0, 40))
    d = ImageDraw.Draw(canvas)
    d.text((4, 1), text, fill=(200, 30, 30) if hot else (20, 20, 20), font=tiny_b)
    d.text((4, 21), sub, fill=(200, 30, 30) if hot else (90, 90, 90), font=tiny)
    if hot:
        d.rectangle([0, 40, img.width - 1, img.height + 39], outline=(220, 30, 30), width=4)
    return canvas


def fitw(img, w):
    return img.resize((w, round(img.height * w / img.width)), Image.BILINEAR)


tiny_b = ImageFont.truetype(FONT, 15, index=3)
tiny = ImageFont.truetype(FONT, 13, index=3)
summary = []
for item in a.videos:
    fold, key = item.split(':')
    fold = int(fold); c, q = key.split('/')
    cname = names(fold)[c]
    z = np.load(a.pass1.format(split=a.split, fold=fold) + f'/masks/{c}_{q}.npz')
    zb = np.load(a.base.format(split=a.split, fold=fold) + f'/masks/{c}_{q}.npz')
    assert list(zb['support']) == list(z['support']), 'baseline used different supports'
    m1, stab, m0 = unpack(z), z['stab'], unpack(zb)
    frames = [str(x) for x in z['frames']]
    T = len(frames)
    paths = [f'{a.root}/{q}/origin/{fr}' for fr in frames]
    prop, ok = propagate(feats(paths), m1, stab)
    gt = np.stack([np.array(Image.open(f'{a.root}/{q}/mask/{fr[:-4]}.png').resize(EVAL[::-1], Image.NEAREST)) == int(c)
                   for fr in frames])
    Jv = lambda m: [100 * db_eval_iou(gt[t], m[t]) for t in range(T)]
    j0, j1, j2 = Jv(m0), Jv(m1), Jv(prop)
    tag = f'{cname}_{q}'
    summary.append({'fold': fold, 'key': key, 'class': cname, 'frames': T, 'J_orig': round(np.mean(j0), 1),
                    'J_per_frame': round(np.mean(j1), 1), 'J_final': round(np.mean(j2), 1),
                    'trusted_frames': [frames[t] for t in ok], 'support': [str(s) for s in z['support']]})
    print(f'{tag}: J orig {np.mean(j0):.1f} | per-frame {np.mean(j1):.1f} | final {np.mean(j2):.1f}  ({T} frames)', flush=True)

    # query row: GT | original INSID3 | our per-frame (pass 1) | final
    def qpanels(t):
        img = Image.open(paths[t]).convert('RGB').resize(EVAL[::-1], Image.BILINEAR)
        trusted = ' ★可信幀' if t in ok else ''
        return [label(fit(overlay(img, gt[t], (40, 90, 230))), '正確答案', f'第 {t + 1}/{T} 幀{trusted}'),
                label(fit(overlay(img, m0[t], (160, 60, 200))), '原始 INSID3（逐幀）', f'J = {j0[t]:.0f}'),
                label(fit(overlay(img, m1[t], (240, 140, 20))), '我們：改良逐幀', f'J = {j1[t]:.0f}'),
                label(fit(overlay(img, prop[t], (30, 170, 60))), '我們：最終（可信幀傳播）', f'J = {j2[t]:.0f}', star=True)]

    qw = 4 * a.width + 3 * 6
    sw = (qw - 4 * 6) // 5
    # support row: the 5 support videos play in a loop; the frame actually given to the model is boxed in red
    sup_vids = []
    for k, s in enumerate(z['support']):
        sv, sf = str(s).split('/')
        sfr = sorted(os.listdir(f'{a.root}/{sv}/origin'))
        used = sfr.index(sf + '.jpg')
        pan = []
        for i, fr in enumerate(sfr):
            im = Image.open(f'{a.root}/{sv}/origin/{fr}').convert('RGB').resize(EVAL[::-1], Image.BILINEAR)
            mk = np.array(Image.open(f'{a.root}/{sv}/mask/{fr[:-4]}.png').resize(EVAL[::-1], Image.NEAREST)) == int(c)
            hot = i == used
            ov = overlay(im, mk, (230, 40, 40))
            pan.append(label_small(fitw(ov, sw), f'支援影片 {k + 1}',
                                   '★ 模型只看這一幀' if hot else f'第 {i + 1}/{len(sfr)} 幀（用第 {used + 1} 幀）', hot))
            if hot:
                still = label(fit(ov), f'支援圖 {k + 1}（給模型的）', f'來自另一支影片的第 {used + 1} 幀')
        sup_vids.append((pan, still))

    n_gif = T if a.max_frames <= 0 else min(a.max_frames, T)   # 0 = every frame
    idx = np.linspace(0, T - 1, n_gif).round().astype(int)
    gif = []
    for t in idx:
        top = [pan[t % len(pan)] for pan, _ in sup_vids]
        bot = qpanels(t)
        H1 = max(p.height for p in top); H2 = max(p.height for p in bot)
        canvas = Image.new('RGB', (qw, H1 + 10 + H2), (255, 255, 255))
        x = 0
        for p in top:
            canvas.paste(p, (x, 0)); x += sw + 6
        x = 0
        for p in bot:
            canvas.paste(p, (x, H1 + 10)); x += p.width + 6
        if a.gif_scale != 1:
            canvas = canvas.resize((round(canvas.width * a.gif_scale), round(canvas.height * a.gif_scale)), Image.LANCZOS)
        gif.append(canvas.quantize(colors=a.colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    gif[0].save(f'{a.out}/{tag}.gif', save_all=True, append_images=gif[1:], duration=a.ms, loop=0, optimize=True)

    # static figure: row 0 = the 5 support frames exactly as given; rows 1-4 = 5 query frames x (GT, orig, per-frame, final)
    sel = np.linspace(0, T - 1, 5).round().astype(int)
    cols = [qpanels(t) for t in sel]
    pw, ph = cols[0][0].width, cols[0][0].height
    sups = [still for _, still in sup_vids]
    sh = max(p.height for p in sups)
    strip = Image.new('RGB', (5 * pw + 4 * 6, sh + 10 + 4 * ph + 3 * 6), (255, 255, 255))
    for i, p in enumerate(sups):
        strip.paste(p, (i * (pw + 6), 0))
    for i, col in enumerate(cols):
        for r, p in enumerate(col):
            strip.paste(p, (i * (pw + 6), sh + 10 + r * (ph + 6)))
    strip.save(f'{a.out}/{tag}_frames.jpg', quality=85)

with open(f'{a.out}/summary.json', 'w') as fh:
    json.dump(summary, fh, indent=1, ensure_ascii=False)
