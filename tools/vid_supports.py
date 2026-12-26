"""[Ours] Show the support frames (with masks) that fsvos_minivspw.py used for one query video.

Replays the same support sampling as fsvos_minivspw.py (same rng order, no model), so the frames match
the run with the given --seed / --shots / --oracle-self.

  python tools/vid_supports.py --split val --fold 2 --key 41/56_xxx --out viz/sup_base.png [--oracle-self] [--en]
"""
import argparse, json, os, random
from collections import OrderedDict
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
ap = argparse.ArgumentParser()
ap.add_argument('--root', default='data_ref/VSPW_480p/data')
ap.add_argument('--lists', default='data_ref/VSPW_lists/nminivspw_pascal')
ap.add_argument('--split', default='val'); ap.add_argument('--fold', type=int, required=True)
ap.add_argument('--seed', type=int, default=42); ap.add_argument('--shots', type=int, default=5)
ap.add_argument('--oracle-self', action='store_true'); ap.add_argument('--key', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--en', action='store_true')
ap.add_argument('--h', type=int, default=200)
a = ap.parse_args()

classes = {int(k): v for k, v in json.load(open(f'{a.lists}/class_{a.split}_{a.fold}.json')).items()}
seqs = OrderedDict((c, OrderedDict()) for c in classes)
for line in open(f'{a.lists}/{a.split}_{a.fold}.txt'):
    v, f = line.split()
    stem = os.path.basename(f)[:-4]
    m = np.array(Image.open(f'{a.root}/{v}/mask/{stem}.png'))
    for c in np.unique(m):
        if int(c) in seqs:
            seqs[int(c)].setdefault(v, []).append(stem)

rng = random.Random(a.seed)
found = None
for c, vids in seqs.items():
    names = list(vids)
    for q in names:
        pool = [v for v in names if v != q] or [q]
        sup = rng.sample(pool * a.shots, a.shots) if len(pool) < a.shots else rng.sample(pool, a.shots)
        sup_frames = [(v, rng.choice(vids[v])) for v in sup]
        if a.oracle_self:
            sup_frames[-1] = (q, random.Random(f'{c}/{q}').choice(vids[q]))
        if f'{c}/{q}' == a.key:
            found = (c, q, sup_frames)
c, q, sup_frames = found

H = a.h; tiles = []
for v, s in sup_frames:
    im = Image.open(f'{a.root}/{v}/origin/{s}.jpg').convert('RGB')
    W = round(im.width * H / im.height)
    x = np.array(im.resize((W, H), Image.BILINEAR)).astype(np.float32)
    mk = np.array(Image.open(f'{a.root}/{v}/mask/{s}.png').resize((W, H), Image.NEAREST)) == c
    x[mk] = 0.45 * x[mk] + 0.55 * np.array((220, 40, 40))
    t = Image.fromarray(x.astype(np.uint8)); d = ImageDraw.Draw(t)
    if v == q:
        d.rectangle((0, 0, W - 1, H - 1), outline=(220, 40, 40), width=7)
        lab = 'same video' if a.en else '同一部影片'
        d.rectangle((0, H - 34, 16 * len(lab) + 12 if a.en else 150, H), fill=(220, 40, 40))
        d.text((6, H - 33), lab, font=ImageFont.truetype(FONT, 24), fill=(255, 255, 255))
    tiles.append(t)
G = 8
S = Image.new('RGB', (sum(t.width for t in tiles) + G * (len(tiles) - 1), H), (255, 255, 255))
x = 0
for t in tiles:
    S.paste(t, (x, 0)); x += t.width + G
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
S.save(a.out)
print(a.out, [f'{v}/{s}' for v, s in sup_frames])
