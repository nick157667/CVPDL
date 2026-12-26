"""[Ours] Query frame (ground truth) next to the support sets of several seeds, for one MiniVSPW val query.

  python tools/vid_support_compare.py --fold 2 --key 41/56_xxx --seeds 42,43 --labels "J&F 28,J&F 87" --out x.png
"""
import argparse, json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
ROOT = 'data_ref/VSPW_480p/data'
RUNS = {42: 'output/fsvos/val{f}_tsel', 43: 'output/fsvos/val{f}_tsel_s43', 44: 'output/fsvos/val{f}_tsel_s44'}
ap = argparse.ArgumentParser()
ap.add_argument('--fold', type=int, required=True); ap.add_argument('--key', required=True)
ap.add_argument('--seeds', required=True); ap.add_argument('--labels', required=True)
ap.add_argument('--colors', default='30,170,60;240,140,20'); ap.add_argument('--out', required=True)
ap.add_argument('--h', type=int, default=170)
a = ap.parse_args()
c, q = int(a.key.split('/')[0]), a.key.split('/')[1]
H = a.h; G = 8; font = lambda s: ImageFont.truetype(FONT, s)


def tile(v, s, col, h=H):
    im = Image.open(f'{ROOT}/{v}/origin/{s}.jpg').convert('RGB')
    w = round(im.width * h / im.height)
    x = np.array(im.resize((w, h), Image.BILINEAR)).astype(np.float32)
    m = np.array(Image.open(f'{ROOT}/{v}/mask/{s}.png').resize((w, h), Image.NEAREST)) == c
    x[m] = 0.45 * x[m] + 0.55 * np.array(col)
    return Image.fromarray(x.astype(np.uint8))


seeds = [int(s) for s in a.seeds.split(',')]; labels = a.labels.split(','); cols = [tuple(map(int, c_.split(','))) for c_ in a.colors.split(';')]
sups = [json.load(open(RUNS[s].format(f=a.fold) + '/results.json'))[a.key]['support'] for s in seeds]
z = np.load(RUNS[42].format(f=a.fold) + f'/masks/{c}_{q}.npz')
fr = [str(x) for x in z['frames']]; s0 = fr[len(fr) // 2]; s0 = s0[:-4] if s0.endswith('.jpg') else s0
QH = len(seeds) * H + (len(seeds) - 1) * G
qt = tile(q, s0, (40, 110, 230), QH)
rows = [[tile(*sp.split('/'), (220, 40, 40)) for sp in sup] for sup in sups]
LW = 210
W = qt.width + 3 * G + LW + max(sum(t.width for t in r) + G * (len(r) - 1) for r in rows)
TOP = 40
S = Image.new('RGB', (W, QH + TOP), (255, 255, 255)); d = ImageDraw.Draw(S)
d.text((0, 2), 'Query video (ground truth)', font=font(26), fill=(20, 20, 20))
d.text((qt.width + 3 * G, 2), 'Support frames from other videos (red = mask)', font=font(26), fill=(20, 20, 20))
S.paste(qt, (0, TOP))
for i, (r, lab, col) in enumerate(zip(rows, labels, cols)):
    y = TOP + i * (H + G); x = qt.width + 3 * G
    d.rectangle((x, y, x + 8, y + H), fill=col)
    for j, ln in enumerate(lab.split('|')):
        d.text((x + 18, y + H // 2 - 36 + 38 * j), ln, font=font(30 if j == 0 else 24), fill=(20, 20, 20) if j == 0 else (90, 90, 90))
    x += LW
    for t in r:
        S.paste(t, (x, y)); x += t.width + G
S.save(a.out)
print(a.out, sups)
