"""Official DAVIS 2017 semi-supervised metrics (J region similarity, F boundary accuracy),
re-implemented from davisvideochallenge/davis2017-evaluation (metrics.py / evaluation.py)
without the cv2 / skimage dependencies (cv2.dilate with a skimage disk == binary dilation
with the same disk structure).

Protocol: one label map per frame (objects mutually exclusive); the first and the last
frame of every sequence are excluded; J/F are averaged over frames per object, then over
objects; J&F = (J + F) / 2.
"""
import numpy as np
from scipy import ndimage


def db_eval_iou(gt: np.ndarray, pred: np.ndarray, void: np.ndarray | None = None) -> float:
    nv = np.ones_like(gt, bool) if void is None else ~void
    inter = np.sum(gt & pred & nv)
    union = np.sum((gt | pred) & nv)
    return 1.0 if np.isclose(union, 0) else inter / union


def _seg2bmap(seg: np.ndarray) -> np.ndarray:
    seg = seg.astype(bool)
    e = np.zeros_like(seg); s = np.zeros_like(seg); se = np.zeros_like(seg)
    e[:, :-1] = seg[:, 1:]
    s[:-1, :] = seg[1:, :]
    se[:-1, :-1] = seg[1:, 1:]
    b = seg ^ e | seg ^ s | seg ^ se
    b[-1, :] = seg[-1, :] ^ e[-1, :]
    b[:, -1] = seg[:, -1] ^ s[:, -1]
    b[-1, -1] = 0
    return b


def _disk(r: int) -> np.ndarray:
    L = np.arange(-r, r + 1)
    X, Y = np.meshgrid(L, L)
    return (X ** 2 + Y ** 2) <= r ** 2


def db_eval_boundary(gt: np.ndarray, pred: np.ndarray, void: np.ndarray | None = None,
                     bound_th: float = 0.008) -> float:
    nv = np.ones_like(gt, bool) if void is None else ~void
    bound_pix = bound_th if bound_th >= 1 else int(np.ceil(bound_th * np.linalg.norm(pred.shape)))
    fg_b = _seg2bmap(pred & nv)
    gt_b = _seg2bmap(gt & nv)
    # dilation by a disk of radius r == Euclidean distance to the boundary <= r (exact, faster)
    fg_dil = ndimage.distance_transform_edt(~fg_b) <= bound_pix if fg_b.any() else fg_b
    gt_dil = ndimage.distance_transform_edt(~gt_b) <= bound_pix if gt_b.any() else gt_b
    gt_match = gt_b & fg_dil
    fg_match = fg_b & gt_dil
    n_fg, n_gt = fg_b.sum(), gt_b.sum()
    if n_fg == 0 and n_gt > 0:
        p, r = 1.0, 0.0
    elif n_fg > 0 and n_gt == 0:
        p, r = 0.0, 1.0
    elif n_fg == 0 and n_gt == 0:
        p, r = 1.0, 1.0
    else:
        p, r = fg_match.sum() / n_fg, gt_match.sum() / n_gt
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def eval_sequence(gt_labels: list, pred_labels: list, objs: list, per_object_preds=None):
    """gt_labels / pred_labels: lists over ALL frames (index 0 = first frame) of (H, W) int maps.
    per_object_preds: optional {obj: [bool maps]} to evaluate overlapping per-object masks
    (old, non-official protocol). Returns {obj: (J, F)} over frames 1..T-2."""
    out = {}
    T = len(gt_labels)
    for o in objs:
        js, fs = [], []
        for t in range(1, T - 1):
            g = gt_labels[t]
            void = g == 255
            gm = g == o
            pm = per_object_preds[o][t] if per_object_preds is not None else pred_labels[t] == o
            js.append(db_eval_iou(gm, pm, void))
            fs.append(db_eval_boundary(gm, pm, void))
        out[o] = (float(np.mean(js)), float(np.mean(fs)))
    return out
