"""Check that models/insid3_v2.py with default options reproduces the original
INSID3 masks exactly, and that fast_ops=True is also output-identical.
Usage: python tools/check_equivalence.py [n_episodes]"""
import sys, numpy as np, random, torch
sys.path.insert(0, '.')
from types import SimpleNamespace
from models import _build_encoder
from models.insid3_orig import INSID3 as Orig
from models.insid3 import INSID3 as V2
from datasets import build_dataset

n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
enc = _build_encoder('large').cuda().eval()
kw = dict(encoder=enc, resize_to_orig_size=False)
models = {'orig': Orig(**kw), 'v2-default': V2(**kw), 'v2-fast_ops': V2(fast_ops=True, **kw)}
for shots in (1, 5):
    np.random.seed(0); random.seed(0); torch.manual_seed(0)
    ds = build_dataset('coco', SimpleNamespace(data_root='data', fold=0, shots=shots))
    diff = {k: 0 for k in models}
    for i in range(n):
        b = ds[i]
        out = {}
        for k, m in models.items():
            for im, mk in zip(b['ref_imgs'], b['ref_masks']):
                m.set_reference(im, mk)
            m.set_target(b['tgt_img'])
            out[k] = m.segment()
        for k in models:
            diff[k] += int((out[k] != out['orig']).sum().item() > 0)
    print(f'{shots}-shot, {n} episodes: #episodes with any pixel differing from orig:', diff)
