"""Extra benchmarks NOT used in the INSID3 paper (added for this project).

Protocols follow the standard few-shot segmentation code bases so numbers are
comparable with the literature:
  pascal5i   PASCAL-5i, HSNet protocol (4 folds, 1000 episodes/fold, 255 = ignore)
  fss1000    FSS-1000, HSNet protocol (240 test classes, all 2400 test images)
  deepglobe  DeepGlobe (PATNet preprocessed), PATNet protocol (6 classes, 600 episodes)
  perseg     PerSeg, PerSAM protocol (image 00 of each object = reference, rest = targets)
  kvasir     Kvasir-SEG polyps, same random-pair protocol as the paper's Chest X-ray (600 episodes)

All loaders return the dict format of the other INSID3 datasets:
  tgt_img (PIL), tgt_mask (H,W float), ref_imgs [PIL], ref_masks [(H,W)], class_id, [tgt_ignore_idx]
"""
from __future__ import annotations

import glob
import os
from os.path import join

import numpy as np
import PIL.Image as Image
import torch
from torch.utils.data import Dataset

SPLITS = join(os.path.dirname(__file__), 'splits')


def _binary(path: str) -> torch.Tensor:
    m = torch.tensor(np.array(Image.open(path).convert('L')))
    return (m >= 128).float()


def _rgb(path: str) -> Image.Image:
    return Image.open(path).convert('RGB')


# ───────────────────────── PASCAL-5i ─────────────────────────
class DatasetPascal5i(Dataset):
    nfolds, nclass = 4, 20

    def __init__(self, datapath: str, fold: int, shot: int):
        self.benchmark, self.fold, self.shot = 'pascal5i', fold, shot
        self.img_path = join(datapath, 'VOC2012', 'JPEGImages')
        self.ann_path = join(datapath, 'VOC2012', 'SegmentationClassAug')
        n = self.nclass // self.nfolds
        self.class_ids = [fold * n + i for i in range(n)]
        with open(join(SPLITS, 'pascal5i', f'val_fold{fold}.txt')) as f:
            lines = f.read().split('\n')[:-1]
        self.img_metadata = [[l.split('__')[0], int(l.split('__')[1]) - 1] for l in lines]
        self.classwise = {c: [n_ for n_, c_ in self.img_metadata if c_ == c] for c in self.class_ids}

    def __len__(self) -> int:
        return 1000

    def _cmask(self, name):
        return torch.tensor(np.array(Image.open(join(self.ann_path, name + '.png')))).float()

    def __getitem__(self, idx: int) -> dict:
        idx %= len(self.img_metadata)
        tgt, c = self.img_metadata[idx]
        refs = []
        while len(refs) < self.shot:
            r = np.random.choice(self.classwise[c], 1, replace=False)[0]
            if r != tgt:
                refs.append(r)
        tc = self._cmask(tgt)
        ignore = (tc / 255).floor()
        tgt_mask = (tc == c + 1).float()
        ref_masks = [(self._cmask(r) == c + 1).float() for r in refs]
        return {'tgt_img': _rgb(join(self.img_path, tgt + '.jpg')), 'tgt_mask': tgt_mask, 'tgt_ignore_idx': ignore,
                'ref_imgs': [_rgb(join(self.img_path, r + '.jpg')) for r in refs], 'ref_masks': ref_masks,
                'class_id': torch.tensor(c)}


# ───────────────────────── FSS-1000 ─────────────────────────
class DatasetFSS1000(Dataset):
    def __init__(self, datapath: str, shot: int):
        self.benchmark, self.shot = 'fss1000', shot
        self.base = join(datapath, 'FSS-1000')
        with open(join(SPLITS, 'fss', 'test.txt')) as f:
            self.categories = sorted(f.read().split('\n')[:-1])
        self.class_ids = list(range(760, 1000))
        self.img_metadata = []
        for cat in self.categories:
            self.img_metadata += sorted(p for p in glob.glob(join(self.base, cat, '*.jpg')))

    def __len__(self) -> int:
        return len(self.img_metadata)

    def __getitem__(self, idx: int) -> dict:
        tgt = self.img_metadata[idx]
        cat_dir = os.path.dirname(tgt)
        c = self.categories.index(os.path.basename(cat_dir)) + 760
        refs = []
        while len(refs) < self.shot:
            r = join(cat_dir, f'{np.random.choice(range(1, 11), 1, replace=False)[0]}.jpg')
            if r != tgt:
                refs.append(r)
        return {'tgt_img': _rgb(tgt), 'tgt_mask': _binary(tgt[:-4] + '.png'),
                'ref_imgs': [_rgb(r) for r in refs], 'ref_masks': [_binary(r[:-4] + '.png') for r in refs],
                'class_id': torch.tensor(c)}


# ───────────────────────── DeepGlobe ─────────────────────────
class DatasetDeepGlobe(Dataset):
    def __init__(self, datapath: str, shot: int, num: int = 600):
        self.benchmark, self.shot, self.num = 'deepglobe', shot, num
        self.base = join(datapath, 'Deepglobe')
        self.categories = ['1', '2', '3', '4', '5', '6']
        self.class_ids = list(range(6))
        self.classwise = {c: sorted(glob.glob(join(self.base, c, 'test', 'origin', '*.jpg'))) for c in self.categories}

    def __len__(self) -> int:
        return self.num

    def _mask(self, img_path):
        cat_root = os.path.dirname(os.path.dirname(img_path))
        return _binary(join(cat_root, 'groundtruth', os.path.basename(img_path)[:-4] + '.png'))

    def __getitem__(self, idx: int) -> dict:
        c = idx % len(self.class_ids)
        pool = self.classwise[self.categories[c]]
        tgt = np.random.choice(pool, 1, replace=False)[0]
        refs = []
        while len(refs) < self.shot:
            r = np.random.choice(pool, 1, replace=False)[0]
            if r != tgt:
                refs.append(r)
        return {'tgt_img': _rgb(tgt), 'tgt_mask': self._mask(tgt),
                'ref_imgs': [_rgb(r) for r in refs], 'ref_masks': [self._mask(r) for r in refs],
                'class_id': torch.tensor(c)}


# ───────────────────────── PerSeg ─────────────────────────
class DatasetPerSeg(Dataset):
    """Each object is its own class; reference = 00, every other image is a target."""

    def __init__(self, datapath: str, shot: int = 1):
        self.benchmark = 'perseg'
        self.base = join(datapath, 'PerSeg')
        self.objects = sorted(n for n in os.listdir(join(self.base, 'Images')) if not n.startswith('.'))
        self.class_ids = list(range(len(self.objects)))
        self.episodes = []
        for c, obj in enumerate(self.objects):
            imgs = sorted(glob.glob(join(self.base, 'Images', obj, '*.jpg')))
            self.episodes += [(c, obj, imgs[0], t) for t in imgs[1:]]

    def __len__(self) -> int:
        return len(self.episodes)

    def _mask(self, obj, img_path):
        # PerSeg masks are palette PNGs with raw values {0, 1}
        p = join(self.base, 'Annotations', obj, os.path.basename(img_path)[:-4] + '.png')
        return torch.tensor(np.array(Image.open(p)) > 0).float()

    def __getitem__(self, idx: int) -> dict:
        c, obj, ref, tgt = self.episodes[idx]
        return {'tgt_img': _rgb(tgt), 'tgt_mask': self._mask(obj, tgt),
                'ref_imgs': [_rgb(ref)], 'ref_masks': [self._mask(obj, ref)], 'class_id': torch.tensor(c)}


# ───────────────────────── Kvasir-SEG ─────────────────────────
class DatasetKvasir(Dataset):
    def __init__(self, datapath: str, shot: int, num: int = 600):
        self.benchmark, self.shot, self.num = 'kvasir', shot, num
        self.base = join(datapath, 'Kvasir-SEG')
        self.class_ids = [0]
        self.images = sorted(glob.glob(join(self.base, 'images', '*.jpg')))

    def __len__(self) -> int:
        return self.num

    def _mask(self, img_path):
        return _binary(join(self.base, 'masks', os.path.basename(img_path)[:-4] + '.png'))

    def __getitem__(self, idx: int) -> dict:
        tgt = np.random.choice(self.images, 1, replace=False)[0]
        refs = []
        while len(refs) < self.shot:
            r = np.random.choice(self.images, 1, replace=False)[0]
            if r != tgt:
                refs.append(r)
        return {'tgt_img': _rgb(tgt), 'tgt_mask': self._mask(tgt),
                'ref_imgs': [_rgb(r) for r in refs], 'ref_masks': [self._mask(r) for r in refs],
                'class_id': torch.tensor(0)}


def build_pascal5i(args):
    return DatasetPascal5i(args.data_root, args.fold, args.shots)


def build_fss1000(args):
    return DatasetFSS1000(args.data_root, args.shots)


def build_deepglobe(args):
    return DatasetDeepGlobe(args.data_root, args.shots)


def build_perseg(args):
    return DatasetPerSeg(args.data_root, args.shots)


def build_kvasir(args):
    return DatasetKvasir(args.data_root, args.shots)
