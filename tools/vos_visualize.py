"""Visualise DAVIS results: ground truth vs. original INSID3 vs. our VOS variant.

Needs predicted masks saved by tools/vos_insid3.py --save-masks DIR
(layout DIR/<video>/<obj>/<frame>.png).

Outputs for each video:
  <out>/<video>_frames.png   rows = GT / original / ours, columns = sampled frames
  <out>/<video>.gif          animated side-by-side: original (left) | ours (right)

Usage: [VIS_NAMES='left|right'] python tools/vos_visualize.py <orig_mask_dir> <ours_mask_dir> <out_dir> <video> [<video> ...]
"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw

ROOT = 'data_ref/DAVIS/DAVIS'
COLORS = [(237, 69, 71), (37, 125, 224), (0, 184, 148), (242, 166, 0), (106, 76, 226), (238, 127, 172)]


def overlay(img, masks):
    a = np.asarray(img).astype(np.float32)
    for k, m in enumerate(masks):
        if m is not None and m.any():
            a[m] = 0.45 * a[m] + 0.55 * np.array(COLORS[k % len(COLORS)])
    return Image.fromarray(a.astype(np.uint8))


def load_pred(d, video, obj, frame):
    """Per-object masks (DIR/<video>/<obj>/<frame>.png, from vos_insid3.py) or one label map
    per frame (DIR/<video>/<frame>.png, from vos_fuse.py --save)."""
    p = os.path.join(d, video, str(obj), frame + '.png')
    if os.path.exists(p):
        return np.array(Image.open(p)) > 127
    p = os.path.join(d, video, frame + '.png')
    return np.array(Image.open(p)) == obj if os.path.exists(p) else None


def label(im, text):
    im = im.copy(); dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 8 * len(text) + 10, 20], fill=(0, 0, 0)); dr.text((5, 4), text, fill=(255, 255, 255))
    return im


def main(orig_dir, ours_dir, out, videos, name_a='original INSID3', name_b='ours'):
    os.makedirs(out, exist_ok=True)
    for v in videos:
        frames = sorted(f[:-4] for f in os.listdir(os.path.join(ROOT, 'JPEGImages/480p', v)))
        ann0 = np.array(Image.open(os.path.join(ROOT, 'Annotations/480p', v, frames[0] + '.png')))
        objs = [int(o) for o in np.unique(ann0) if o not in (0, 255)]
        rows = {'ground truth': [], name_a: [], name_b: []}
        gif = []
        for t, fr in enumerate(frames[1:], 1):
            img = Image.open(os.path.join(ROOT, 'JPEGImages/480p', v, fr + '.jpg')).convert('RGB')
            gt = np.array(Image.open(os.path.join(ROOT, 'Annotations/480p', v, fr + '.png')))
            g = overlay(img, [gt == o for o in objs])
            a = overlay(img, [load_pred(orig_dir, v, o, fr) for o in objs])
            b = overlay(img, [load_pred(ours_dir, v, o, fr) for o in objs])
            rows['ground truth'].append(g); rows[name_a].append(a); rows[name_b].append(b)
            w, h = a.size
            canvas = Image.new('RGB', (2 * w + 10, h), 'white')
            canvas.paste(label(a, name_a), (0, 0)); canvas.paste(label(b, name_b), (w + 10, 0))
            gif.append(canvas.resize((canvas.width // 2, canvas.height // 2)))
        # one shared palette for all frames (built from a mosaic of sampled frames + the mask
        # colours), no dithering -> colours stay identical frame to frame (no flicker)
        samp = gif[::max(1, len(gif) // 16)]
        w0, h0 = gif[0].size
        mosaic = Image.new('RGB', (w0, h0 * len(samp) + 8))
        for i, f in enumerate(samp):
            mosaic.paste(f, (0, i * h0))
        for k, c in enumerate(COLORS):   # guarantee the overlay colours are in the palette
            mosaic.paste(Image.new('RGB', (8, 8), c), (8 * k, h0 * len(samp)))
        pal = mosaic.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        frames_q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in gif]
        frames_q[0].save(os.path.join(out, f'{v}.gif'), save_all=True, append_images=frames_q[1:],
                         duration=80, loop=0, optimize=False, disposal=1)
        idx = np.linspace(0, len(rows[name_b]) - 1, 5).astype(int)
        w, h = rows[name_b][0].size; s = 0.5
        tw, th = int(w * s), int(h * s)
        grid = Image.new('RGB', (len(idx) * tw + 160, 3 * th), 'white')
        dr = ImageDraw.Draw(grid)
        for r, (name, ims) in enumerate(rows.items()):
            dr.text((5, r * th + th // 2), name.replace(' (', '\n('), fill=(25, 25, 25))
            for c, i in enumerate(idx):
                grid.paste(ims[i].resize((tw, th)), (160 + c * tw, r * th))
        grid.save(os.path.join(out, f'{v}_frames.png'))
        print('saved', v)


if __name__ == '__main__':
    # optional names: VIS_NAMES='left name|right name'
    names = os.environ.get('VIS_NAMES', 'original INSID3|ours').split('|')
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:], *names)
