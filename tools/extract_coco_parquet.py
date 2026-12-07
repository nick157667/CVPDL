"""Extract COCO 2014 images from the HF parquet mirror (justram/COCO2014-Images).

The mirror's `image_id` column is the Karpathy-split `imgid` (an index), NOT the
COCO id, so we map it through the Karpathy metadata (yerevann/coco-karpathy:
imgid -> filepath/filename). Every written image is checked against its
COCO-20i annotation PNG: width/height must match, otherwise it is skipped.

Output: <COCO2014>/<split>/COCO_<split>_<cocoid:012d>.jpg (original JPEG bytes)

Usage: python -I tools/extract_coco_parquet.py <image parquet dir> <karpathy parquet dir> <COCO2014 dir>
"""
import glob
import io
import os
import sys

import pyarrow.parquet as pq
from PIL import Image


def main(pq_dir: str, karpathy_dir: str, coco_dir: str) -> None:
    imgid2name = {}
    for f in glob.glob(os.path.join(karpathy_dir, '*.parquet')):
        t = pq.read_table(f, columns=['imgid', 'filepath', 'filename'])
        for i, fp, fn in zip(*(t.column(c).to_pylist() for c in ('imgid', 'filepath', 'filename'))):
            imgid2name[i] = (fp, fn)
    print(f'karpathy entries: {len(imgid2name)}')

    n = skipped = mismatched = 0
    for f in sorted(glob.glob(os.path.join(pq_dir, '*.parquet'))):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=512, columns=['image_id', 'image']):
            for iid, img in zip(batch.column('image_id').to_pylist(), batch.column('image').to_pylist()):
                split, fname = imgid2name[iid]
                ann = os.path.join(coco_dir, 'annotations', split, fname[:-4] + '.png')
                if not os.path.exists(ann):
                    skipped += 1
                    continue
                if Image.open(io.BytesIO(img['bytes'])).size != Image.open(ann).size:
                    mismatched += 1
                    continue
                os.makedirs(os.path.join(coco_dir, split), exist_ok=True)
                with open(os.path.join(coco_dir, split, fname), 'wb') as fp:
                    fp.write(img['bytes'])
                n += 1
        print(f'{os.path.basename(f)}: written {n}, no-annotation {skipped}, size-mismatch {mismatched}', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:4])
