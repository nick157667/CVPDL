"""ISIC 2018 preprocessing, re-implementing DR-Adapter's data_util/ISIC_Split.py
(same logic, written here instead of executing the downloaded script):
each training image listed in class_id.csv is resized to 512x512 and saved
into <input dir>/{1,2,3}/ according to its class
(seborrheic_keratosis -> 1, nevus -> 2, melanoma -> 3); afterwards the
original top-level .jpg files are removed, as in docs/data.md.

Usage: python tools/prepare_isic.py <class_id.csv> <ISIC2018_Task1-2_Training_Input dir>
"""
import csv
import glob
import os
import sys

from PIL import Image

CLS = {'seborrheic_keratosis': '1', 'nevus': '2', 'melanoma': '3'}


def main(csv_path: str, root: str) -> None:
    for d in CLS.values():
        os.makedirs(os.path.join(root, d), exist_ok=True)
    n = 0
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            src = os.path.join(root, row['ID'] + '.jpg')
            if not os.path.exists(src):
                continue
            Image.open(src).resize((512, 512)).save(os.path.join(root, CLS[row['Class']], row['ID'] + '.jpg'))
            n += 1
    for p in glob.glob(os.path.join(root, '*.jpg')):
        os.remove(p)
    print('saved', n, {d: len(os.listdir(os.path.join(root, d))) for d in CLS.values()})


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
