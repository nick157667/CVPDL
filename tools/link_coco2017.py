"""COCO 2017 images are the COCO 2014 images under the same ids. Create
data/coco2017/{train2017,val2017}/<id:012d>.jpg symlinks to our COCO2014 files
for every image referenced by the LVIS-92i / PACO-Part annotation pickles.
Usage: python tools/link_coco2017.py <pkl>..."""
import os, pickle, re, sys

pat = re.compile(r'(train2017|val2017)/(\d{12})\.jpg')
names = set()
def walk(o, depth=0):
    if depth > 6: return
    if isinstance(o, str):
        m = pat.search(o)
        if m: names.add((m.group(1), m.group(2)))
    elif isinstance(o, dict):
        for k, v in o.items(): walk(k, depth + 1); walk(v, depth + 1)
    elif isinstance(o, (list, tuple)):
        for v in o: walk(v, depth + 1)
for p in sys.argv[1:]:
    walk(pickle.load(open(p, 'rb')))
print('referenced images:', len(names))
src = {}
for split in ('train2014', 'val2014'):
    for f in os.listdir(f'data/COCO2014/{split}'):
        src[f.rsplit('_', 1)[1][:-4]] = os.path.abspath(f'data/COCO2014/{split}/{f}')
missing = 0
for split, iid in names:
    os.makedirs(f'data/coco2017/{split}', exist_ok=True)
    dst = f'data/coco2017/{split}/{iid}.jpg'
    if iid not in src: missing += 1; continue
    if not os.path.lexists(dst): os.symlink(src[iid], dst)
print('missing (no COCO2014 copy):', missing)
