| Method | COCO-20i | LVIS-92i | PASCAL-Part | PACO-Part | SUIM | iSAID |
|---|---|---|---|---|---|---|
| Original INSID3 | 56.0 | 42.1 | 49.3 | 38.4 | 52.1 | 53.0 |
| + Self-support (ours) | 57.9 (+1.9) | 42.1 (-0.0) | 52.4 (+3.1) | 39.3 (+0.9) | 55.1 (+3.0) | 53.7 (+0.6) |
| + Self-support + leak guard (ablation) | 57.0 (+1.1) | 42.1 (+0.0) | 51.3 (+2.0) | 38.8 (+0.4) | 54.0 (+2.0) | 53.2 (+0.2) |
| Pooled clustering (fast) | 55.0 (-0.9) | – | 48.7 (-0.6) | – | 51.2 (-0.9) | – |
| Pooled + Self-support (fast, ours) | 56.9 (+0.9) | 38.5 (-3.6) | 51.7 (+2.4) | 38.6 (+0.2) | 53.4 (+1.3) | 52.0 (-1.0) |
| Original + CRF (paper setting) | 56.5 | – | 49.7 | – | – | – |
| + Self-support + CRF (ours) | 58.5 (+2.0) | – | 52.9 (+3.1) | – | – | – |

### 5-shot COCO-20i
| Method | mIoU |
|---|---|
| Original INSID3 (4 folds) | 64.5 |
| + Self-support (4 folds) | 64.9 (+0.4) |

### Backbone generalisation (DINOv3 ViT-B, COCO-20i, beta tuned on ViT-L)
| Method | mIoU |
|---|---|
| Original INSID3 (4 folds) | 51.9 |
| + Self-support (4 folds) | 52.2 (+0.3) |

### Ablations on the COCO-20i *training* split (500 episodes per fold, folds trn0/trn1)
| Variant | trn0 | trn1 | mean |
|---|---|---|---|
| crf | 58.0 | 56.1 | 57.1 |
| dense-flip | 58.4 | 56.5 | 57.5 |
| dense-t0.60 | 57.5 | 55.4 | 56.5 |
| pamr320 | 56.8 | 54.8 | 55.8 |
| pamr512 | 57.5 | 55.6 | 56.6 |
| pooled-t0.50 | 55.5 | 50.4 | 53.0 |
| pooled-t0.55 | 55.8 | 53.8 | 54.8 |
| pooled-t0.60 | 56.7 | 54.9 | 55.8 |
| pooled-t0.65 | 56.0 | 54.8 | 55.4 |
| ss0.2 | 58.8 | 56.6 | 57.7 |
| ss0.3 | 59.8 | 56.7 | 58.2 |
| ss0.3flip | 60.2 | 57.4 | 58.8 |
| ss0.3pooled | 57.7 | 56.1 | 56.9 |
| ss0.4 | 60.2 | 56.6 | 58.4 |
| ss0.5 | 60.2 | 56.6 | 58.4 |
| ss0.5x2 | 59.7 | 56.9 | 58.3 |
| ss0.7 | 59.9 | 56.9 | 58.4 |
| ssens567 | 60.4 | 56.7 | 58.5 |
| ssgate16 | 60.1 | 56.6 | 58.4 |
| ssguard2 | 59.2 | 56.2 | 57.7 |
| ssguard3 | 60.3 | 57.0 | 58.6 |
| ssguard4 | 59.9 | 57.1 | 58.5 |
| ssintra | 59.8 | 56.7 | 58.3 |
| sspm | 60.4 | 56.7 | 58.5 |
| sspmw | 60.6 | 56.7 | 58.7 |
| sspmwflip | 60.4 | 57.1 | 58.8 |
| ssw | 60.4 | 56.7 | 58.5 |

### Speed (RTX 4090, COCO-20i fold 0, 200 episodes, 1024 px, idle GPU)
| Config | mIoU (200 ep.) | ms / episode | clustering ms |
|---|---|---|---|
| orig | 56.7 | 261 | 157 |
| scipy | 56.7 | 205 | 106 |
| scipy-ss | 59.2 | 203 | 104 |
| pooled | 57.9 | 105 | 7 |
| pooled-ss | 57.6 | 106 | 7 |
| orig-crf | 57.2 | 315 | 157 |
| scipy-ss-crf | 59.8 | 258 | 104 |

### Seed robustness (COCO-20i, 4 folds x 1000 episodes per seed)
| seed | Original | + Self-support | gain |
|---|---|---|---|
| 0 | 56.0 | 57.9 | +1.9 |
| 1 | 56.9 | 58.4 | +1.5 |
| 2 | 55.7 | 57.6 | +1.9 |
| mean ± std | 56.2 ± 0.6 | 58.0 ± 0.4 | +1.8 ± 0.2 |
