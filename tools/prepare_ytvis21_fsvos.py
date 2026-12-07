"""Build a few-shot VOS benchmark from YouTube-VIS 2021 (train split), in the same layout as MiniVSPW,
so that tools/fsvos_minivspw.py runs on it unchanged.

Why 2021: the FSVOS literature (DANet, TTI, HPAN, VIPMT) uses YouTube-VIS 2019, whose official
download (CodaLab) is gone. The 2021 release is mirrored on Hugging Face (see dataset.md). Its
40 classes differ from 2019 (bird replaces eagle/owl, monkey absorbs ape, hand removed,
flying disc / squirrel / whale added, car instead of sedan), so the numbers are NOT comparable to
those papers; we only compare methods on this benchmark.

Protocol (follows DANet's YouTube-VIS FSVOS split rule, on the 2021 classes):
  * train split only (its GT is public), 2,985 videos, 6 fps annotated frames
  * class ids 1..40 in the official (alphabetical) order; fold f tests the 10 classes with (id-1) % 4 == f
  * every (class, video) pair of a test class is a query; the 5 supports come from 5 other videos
    of that class (tools/fsvos_minivspw.py); the whole query video is segmented
  * mask PNG values = class id (union of the instances of that class), 0 = background
Frames are resized to height 480 (masks with nearest), like VSPW_480p.

Usage (env with pyarrow, pycocotools, opencv):
  python tools/prepare_ytvis21_fsvos.py --ann data_ref/YouTubeVIS2021_hf/annotations/cache/ytvis_train.parquet \
      --shards data_ref/YouTubeVIS2021_hf/raw --out data_ref/YTVIS21_480p
"""
import argparse, json, os, random, tarfile
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from pycocotools import mask as mask_utils

ap = argparse.ArgumentParser()
ap.add_argument('--ann', required=True)
ap.add_argument('--shards', required=True, help='folder with the YT-VIS-0000*.tar shards')
ap.add_argument('--out', required=True)
ap.add_argument('--height', type=int, default=480)
ap.add_argument('--workers', type=int, default=8)
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()


def extract_videos():
    dst = f'{a.out}/_mp4'
    os.makedirs(dst, exist_ok=True)
    for name in sorted(os.listdir(a.shards)):
        if not name.endswith('.tar'):
            continue
        with tarfile.open(f'{a.shards}/{name}') as tf:
            for m in tf:
                if m.isfile() and '/train/videos/' in m.name and m.name.endswith('.mp4'):
                    out = f'{dst}/{os.path.basename(m.name)}'
                    if not os.path.exists(out):
                        with tf.extractfile(m) as src, open(out, 'wb') as f:
                            f.write(src.read())
    return dst


def convert(row):
    vid, stems = row['video_name'], json.loads(row['frame_basenames_json'])
    H, W = row['height'], row['width']
    h = a.height; w = round(W * h / H)
    od, md = f'{a.out}/data/{vid}/origin', f'{a.out}/data/{vid}/mask'
    if os.path.exists(md) and len(os.listdir(md)) == len(stems):
        return vid, len(stems), 'skip'
    os.makedirs(od, exist_ok=True); os.makedirs(md, exist_ok=True)
    cap = cv2.VideoCapture(row['video_path'])
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    if len(frames) != len(stems):
        return vid, len(frames), f'frame count {len(frames)} != {len(stems)}'
    lab = np.zeros((len(stems), H, W), np.uint8)
    for mk in json.loads(row['masklets_json']):
        cid = row['cid'][mk['noun_phrase']]
        for t, seg in enumerate(mk['segmentations']):
            if seg and seg.get('counts'):
                cnt = seg['counts'].encode('ascii') if isinstance(seg['counts'], str) else seg['counts']
                lab[t][mask_utils.decode({'counts': cnt, 'size': seg['size']}).astype(bool)] = cid
    for t, s in enumerate(stems):
        img = cv2.resize(frames[t], (w, h), interpolation=cv2.INTER_AREA)
        cv2.imwrite(f'{od}/{s}.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        Image.fromarray(lab[t]).resize((w, h), Image.NEAREST).save(f'{md}/{s}.png')
    return vid, len(stems), 'ok'


if __name__ == '__main__':
    vocab = json.load(open(os.path.join(os.path.dirname(a.ann), 'ytvis_vocab.json')))
    cid = {c: i + 1 for i, c in enumerate(vocab)}          # official 2021 ids are alphabetical
    mp4 = extract_videos()
    t = pq.read_table(a.ann).to_pylist()
    for r in t:
        r['video_path'] = f"{mp4}/{r['video_name']}.mp4"
        r['cid'] = cid
    with ProcessPoolExecutor(a.workers) as ex:
        bad = [x for x in ex.map(convert, t, chunksize=8) if x[2] not in ('ok', 'skip')]
    print('converted', len(t), 'videos; problems:', bad[:20], len(bad))

    # fold lists, in the format of data_ref/VSPW_lists/nminivspw_pascal
    lists = f'{a.out}/lists'
    os.makedirs(lists, exist_ok=True)
    vids = sorted(r['video_name'] for r in t)
    random.Random(a.seed).shuffle(vids)                    # query order (also used by --max-videos)
    present = {r['video_name']: {cid[p] for p in json.loads(r['pos_phrases_json'])} for r in t}
    stems = {r['video_name']: json.loads(r['frame_basenames_json']) for r in t}
    for f in range(4):
        cls = {i: vocab[i - 1] for i in range(1, 41) if (i - 1) % 4 == f}
        json.dump({str(k): v for k, v in cls.items()}, open(f'{lists}/class_test_{f}.json', 'w'))
        with open(f'{lists}/test_{f}.txt', 'w') as fh:
            for v in vids:
                if present[v] & set(cls):
                    for s in stems[v]:
                        fh.write(f'{v} {v}/mask/{s}.png\n')
        n = {c: sum(c in present[v] for v in vids) for c in cls}
        print(f'fold {f}:', ', '.join(f'{cls[c]} {n[c]}' for c in cls))
