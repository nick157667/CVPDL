"""Convert the original SUIM release (RGB colour-coded .bmp masks) into the
"suim-merged" layout expected by datasets/suim.py:

    data/SUIM/images/<name>.jpg
    data/SUIM/masks/<CAT>/<name>.bmp   (binary, 255 = class present)

SUIM colour code (R,G,B thresholded at 128):
    BW 000  HD 001  PF 010  WR 011  RO 100  RI 101  FV 110  SR 111

Usage: python -I tools/prepare_suim.py <extracted SUIM dir> <out dir>
"""
import glob
import os
import shutil
import sys

import numpy as np
from PIL import Image

CODES = {'HD': (0, 0, 1), 'PF': (0, 1, 0), 'WR': (0, 1, 1), 'RO': (1, 0, 0),
         'RI': (1, 0, 1), 'FV': (1, 1, 0), 'SR': (1, 1, 1)}


def main(src: str, out: str) -> None:
    os.makedirs(os.path.join(out, 'images'), exist_ok=True)
    for cat in CODES:
        os.makedirs(os.path.join(out, 'masks', cat), exist_ok=True)

    n = 0
    for split in ('train_val', 'TEST'):
        for mpath in sorted(glob.glob(os.path.join(src, split, 'masks', '*.bmp'))):
            name = os.path.splitext(os.path.basename(mpath))[0]
            ipath = os.path.join(src, split, 'images', name + '.jpg')
            if not os.path.exists(ipath):
                continue
            im = Image.open(mpath)
            if im.mode == 'L':
                # HF copy (SatwikKambham/suim): grayscale class index = R*4 + G*2 + B
                idx = np.array(im).astype(np.int64)
            else:
                rgb = (np.array(im.convert('RGB')) >= 128).astype(np.int64)
                idx = rgb[..., 0] * 4 + rgb[..., 1] * 2 + rgb[..., 2]
            for cat, (r, g, b) in CODES.items():
                m = idx == (r * 4 + g * 2 + b)
                Image.fromarray(m.astype(np.uint8) * 255).save(
                    os.path.join(out, 'masks', cat, name + '.bmp'))
            shutil.copy(ipath, os.path.join(out, 'images', name + '.jpg'))
            n += 1
    print(f'converted {n} images')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
