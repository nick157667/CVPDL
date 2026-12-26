"""[Ours] Frame strips (for print) and GIFs (for slides) comparing several FSVOS outputs on one query video.

  python tools/vid_render.py --root data_ref/VSPW_480p/data --key 41/1163_xxx --title "..." --out DIR/name \
      --row "正確答案:gt" --row "逐幀 tau_select:pass1:output/fsvos/val1_tsel" --row "最終:final:output/vid_cs/viz/val1_base" ...

A row is  label:kind:dir[:color]  with kind gt | pass1 (fsvos_minivspw.py masks) | final (fsvos_propfuse.py
--save-masks, also marks its trusted frames with a star). J (IoU, %) is printed per frame.
Writes <out>_strip.png (N evenly spaced frames) and <out>.gif (every frame, rows side by side).
"""
import argparse, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

EVAL = (240, 424)
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
COL = {'gt': (40, 110, 230), 'orange': (240, 140, 20), 'green': (30, 170, 60), 'purple': (160, 60, 200), 'red': (220, 40, 40)}
ap = argparse.ArgumentParser()
ap.add_argument('--root', required=True); ap.add_argument('--key', required=True)
ap.add_argument('--row', action='append', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--title', default=''); ap.add_argument('--n', type=int, default=6)
ap.add_argument('--frames', default='', help='comma-separated frame indices for the strip (default: evenly spaced)')
ap.add_argument('--en', action='store_true', help='English labels inside the figure')
ap.add_argument('--gif-scale', type=float, default=0.6); ap.add_argument('--ms', type=int, default=120)
a = ap.parse_args()
TX = dict(frame='Frame {}', trusted='★ reliable', mean='video mean J {:.1f}', gmean=' (mean J {:.0f})') if a.en else \
    dict(frame='第 {} 幀', trusted='★ 可信幀', mean='整部平均 J {:.1f}', gmean='（平均 J {:.0f}）')
c, q = a.key.split('/')
unpack = lambda z: np.unpackbits(z['m'], axis=-1)[..., :EVAL[1]].astype(bool)
font = lambda s: ImageFont.truetype(FONT, s)

rows = []
for spec in a.row:
    parts = spec.split(':')
    lab, kind = parts[0], parts[1]
    if kind == 'gt':
        rows.append(dict(label=lab, kind='gt', color=COL['gt'])); continue
    z = np.load(f'{parts[2]}/masks/{c}_{q}.npz' if kind == 'pass1' else f'{parts[2]}/{c}_{q}.npz')
    rows.append(dict(label=lab, kind=kind, m=unpack(z), trusted=set(z['trusted'].tolist()) if 'trusted' in z else set(),
                     frames=[str(f) for f in z['frames']], color=COL[parts[3] if len(parts) > 3 else 'green']))
frames = next(r['frames'] for r in rows if 'frames' in r)
T = len(frames)
img = [np.array(Image.open(f'{a.root}/{q}/origin/{f}').convert('RGB').resize(EVAL[::-1], Image.BILINEAR)) for f in frames]
gt = [np.array(Image.open(f'{a.root}/{q}/mask/{f[:-4]}.png').resize(EVAL[::-1], Image.NEAREST)) == int(c) for f in frames]
for r in rows:
    if r['kind'] == 'gt':
        r['m'] = np.stack(gt)


def iou(g, p):
    u = (g | p).sum(); return 100.0 if u == 0 else 100.0 * (g & p).sum() / u


for r in rows:
    r['J'] = [iou(gt[t], r['m'][t]) for t in range(T)]
    r['Jmean'] = float(np.mean(r['J']))


def tile(t, r, small=False):
    x = img[t].astype(np.float32)
    m = r['m'][t]
    x[m] = 0.45 * x[m] + 0.55 * np.array(r['color'])
    e = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
    e = e | np.roll(e, 1, 0) | np.roll(e, 1, 1)
    x[e] = np.array(r['color'])
    im = Image.fromarray(x.astype(np.uint8))
    d = ImageDraw.Draw(im)
    txt = TX['frame'].format(t + 1) if r['kind'] == 'gt' else f'J {r["J"][t]:.0f}'
    d.rectangle((0, 0, (8 + 13 * len(txt)) if a.en else 92, 30), fill=(0, 0, 0))
    d.text((6, 2), txt, font=font(22), fill=(255, 255, 255))
    if t in r.get('trusted', ()):
        d.rectangle((0, 0, EVAL[1] - 1, EVAL[0] - 1), outline=(255, 210, 0), width=6)
        bw = 140 if a.en else 120
        d.rectangle((EVAL[1] - bw, 0, EVAL[1], 32), fill=(255, 210, 0))
        d.text((EVAL[1] - bw + 6, 1), TX['trusted'], font=font(22), fill=(0, 0, 0))
    return im


# ---- strip ----
idx = [int(i) for i in a.frames.split(',')] if a.frames else [int(round(i)) for i in np.linspace(0, T - 1, a.n)]
LW, G, TH = 400, 8, 56 if a.title else 0
W = LW + len(idx) * (EVAL[1] + G); H = TH + len(rows) * (EVAL[0] + G)
S = Image.new('RGB', (W, H), (255, 255, 255)); d = ImageDraw.Draw(S)
if a.title:
    d.text((10, 8), a.title, font=font(34), fill=(20, 20, 20))
for i, r in enumerate(rows):
    y = TH + i * (EVAL[0] + G)
    d.rectangle((0, y, 10, y + EVAL[0]), fill=r['color'])
    lines = r['label'].split('\\n')
    for j, ln in enumerate(lines):
        d.text((20, y + 70 + 38 * j), ln, font=font(29), fill=(20, 20, 20))
    if r['kind'] != 'gt':
        d.text((20, y + 80 + 38 * len(lines)), TX['mean'].format(r['Jmean']), font=font(26), fill=(90, 90, 90))
    for j, t in enumerate(idx):
        S.paste(tile(t, r), (LW + j * (EVAL[1] + G), y))
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
S.save(f'{a.out}_strip.png', optimize=True)

# ---- gif: rows side by side ----
n = len(rows); hdr = 44
gw = n * EVAL[1] + (n - 1) * G
out = []
for t in range(T):
    C = Image.new('RGB', (gw, hdr + EVAL[0] + (40 if a.title else 0)), (255, 255, 255)); dc = ImageDraw.Draw(C)
    y0 = 0
    if a.title:
        dc.text((6, 4), a.title, font=font(26), fill=(20, 20, 20)); y0 = 40
    for i, r in enumerate(rows):
        x = i * (EVAL[1] + G)
        lab = r['label'].replace('\\n', ' ')
        dc.rectangle((x, y0, x + 8, y0 + hdr - 6), fill=r['color'])
        dc.text((x + 14, y0 + 4), lab + ('' if r['kind'] == 'gt' else TX['gmean'].format(r['Jmean'])), font=font(22), fill=(20, 20, 20))
        C.paste(tile(t, r), (x, y0 + hdr))
    if a.gif_scale != 1:
        C = C.resize((int(C.width * a.gif_scale), int(C.height * a.gif_scale)), Image.LANCZOS)
    out.append(C.convert('P', palette=Image.ADAPTIVE, colors=64))
out[0].save(f'{a.out}.gif', save_all=True, append_images=out[1:], duration=a.ms, loop=0, optimize=True)
print(a.out, T, 'frames', {r['label']: round(r['Jmean'], 1) for r in rows if r['kind'] != 'gt'})
