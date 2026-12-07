"""Build VSPW_480p (short side 480) for the videos used by the MiniVSPW lists
(lists/nminivspw_pascal/{val,test}_*.txt from MSiam/tti_fsvos), mirroring the official
"VSPW 480P" release whose Google Drive file is no longer available.
Frames: bilinear resize; masks: nearest (class ids unchanged).
Usage (insid3/): python tools/prepare_vspw480.py data_ref/VSPW_full/VSPW data_ref/VSPW_480p [lists dir]
"""
import os, sys, glob
from concurrent.futures import ProcessPoolExecutor
from PIL import Image

src, dst = sys.argv[1], sys.argv[2]
L = sys.argv[3] if len(sys.argv) > 3 else 'data_ref/VSPW_lists/nminivspw_pascal'
vids = sorted({l.split()[0] for f in glob.glob(f'{L}/val_*.txt') + glob.glob(f'{L}/test_*.txt') for l in open(f)})


def one(v):
    for sub, ext, rs in (('origin', '.jpg', Image.BILINEAR), ('mask', '.png', Image.NEAREST)):
        os.makedirs(f'{dst}/data/{v}/{sub}', exist_ok=True)
        for p in sorted(glob.glob(f'{src}/data/{v}/{sub}/*{ext}')):
            q = f'{dst}/data/{v}/{sub}/{os.path.basename(p)}'
            if os.path.exists(q):
                continue
            im = Image.open(p)
            w, h = im.size
            s = 480 / min(w, h)
            im = im.resize((round(w * s), round(h * s)), rs)
            im.save(q, quality=95) if ext == '.jpg' else im.save(q)
    return v


with ProcessPoolExecutor(8) as ex:
    for k, _ in enumerate(ex.map(one, vids), 1):
        if k % 50 == 0:
            print(k, '/', len(vids), flush=True)
print('done', len(vids), 'videos')
