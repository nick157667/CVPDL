# 所有實驗數據總表

> 由 `python tools/collect_results.py` 自動產生，**不要手動修改**；重跑腳本即可更新。
> 每一輪實驗的動機、分析與結論見 [../docs/problem_and_solution.md](../docs/problem_and_solution.md)，方法說明見 [../REPORT.md](../REPORT.md)。

## 檔案

| 檔案 | 內容 |
|---|---|
| [image_main.csv](image_main.csv) | 圖片主表：5 個方法 × 28 個 fold |
| [image_runs.csv](image_runs.csv) | **所有**圖片實驗（543 筆），含完整設定欄位與原始結果檔路徑 |
| [fsvos_runs.csv](fsvos_runs.csv) | MiniVSPW 所有版本（val / test，每 fold 的 J、F、各類別） |
| [fsvos_propagation.csv](fsvos_propagation.csv) | 可信幀標籤傳播（第 15、17、18 輪） |
| [fsvos_pervideo_test.csv](fsvos_pervideo_test.csv) | MiniVSPW test 每支影片的 J（原始 INSID3、改良逐幀、最終方法） |
| [fsvos_ytvis21_runs.csv](fsvos_ytvis21_runs.csv) | YouTube-VIS 2021（自建 FSVOS fold）各方法、每 fold、每類別 |
| [davis_runs.csv](davis_runs.csv) | DAVIS 2017 所有版本 |
| [creative_loop.md](creative_loop.md) | 創新循環 18 輪的訓練題 / val 數字 |

## 1. 圖片：論文的 8 個資料集（mIoU，完整測試集，作者環境、官方資料、CRF）

| 資料集 | 論文 | 原版（官方程式重跑） | + Self-Support | + 洩漏閘門 | + 穩定性選 τ（第 2 輪） | + 圖內標籤傳播（第 16 輪）＝最終 |
|---|---|---|---|---|---|---|
| COCO-20i | 57.6 | 56.92 | 57.16 | 57.80 | 57.88 | 58.17 |
| LVIS-92i | 41.8 | 41.95 | 41.15 | 42.07 | 43.36 | 43.36 |
| PASCAL-Part | 50.5 | 49.65 | 52.76 | 52.45 | 53.22 | 53.61 |
| PACO-Part | 38.7 | 38.60 | 39.36 | 39.50 | 41.24 | 41.30 |
| ISIC | 54.4 | 56.10 | 55.79 | 56.03 | 56.25 | 56.83 |
| SUIM | 54.9 | 54.60 | 57.82 | 57.42 | 57.28 | 57.77 |
| iSAID | 52.1 | 51.40 | 52.32 | 52.63 | 52.96 | 52.99 |
| Chest X-ray | 78.8 | 78.90 | 78.89 | 78.89 | 81.00 | 81.64 |
| **平均** | 53.6 | **53.52** | **54.41** | **54.60** | **55.40** | **55.71** |

（每一欄都包含左邊所有改動。資料集分數 = 各 fold 平均；平均 = 8 個資料集平均。報告中的數字是這裡四捨五入到 1 位小數。官方原版的 log 只印到 1 位小數，所以原版欄位的平均可能和報告差 0.05。）

### 1.1 每個 fold

| fold | ref-orig | ref-ss | ref-ssgate | ref-tsel | ref-iprop |
|---|---|---|---|---|---|
| coco-f0 | 55.50 | 56.28 | 57.06 | 57.14 | 57.38 |
| coco-f1 | 61.00 | 61.19 | 61.15 | 60.17 | 60.50 |
| coco-f2 | 55.90 | 55.67 | 56.44 | 56.11 | 56.37 |
| coco-f3 | 55.30 | 55.50 | 56.56 | 58.11 | 58.42 |
| lvis-f0 | 39.80 | 38.07 | 39.48 | 40.18 | 40.05 |
| lvis-f1 | 40.30 | 39.92 | 40.68 | 41.76 | 41.95 |
| lvis-f2 | 43.50 | 42.28 | 43.34 | 43.65 | 43.57 |
| lvis-f3 | 45.50 | 44.53 | 45.67 | 47.69 | 47.63 |
| lvis-f4 | 38.30 | 37.38 | 37.82 | 38.89 | 38.77 |
| lvis-f5 | 44.10 | 43.71 | 44.40 | 45.39 | 45.22 |
| lvis-f6 | 45.20 | 44.16 | 45.50 | 48.00 | 48.16 |
| lvis-f7 | 42.20 | 41.74 | 42.66 | 44.91 | 45.11 |
| lvis-f8 | 42.00 | 41.41 | 42.16 | 42.58 | 42.45 |
| lvis-f9 | 38.60 | 38.27 | 39.01 | 40.58 | 40.73 |
| pascal-f0 | 46.10 | 46.34 | 46.44 | 48.22 | 48.25 |
| pascal-f1 | 53.60 | 62.67 | 61.34 | 61.45 | 62.34 |
| pascal-f2 | 45.20 | 46.51 | 46.44 | 47.50 | 47.81 |
| pascal-f3 | 53.70 | 55.52 | 55.57 | 55.72 | 56.02 |
| paco-f0 | 35.50 | 35.90 | 36.09 | 38.18 | 38.33 |
| paco-f1 | 42.10 | 42.57 | 42.88 | 45.60 | 45.61 |
| paco-f2 | 41.30 | 42.59 | 42.67 | 43.60 | 43.65 |
| paco-f3 | 35.50 | 36.39 | 36.35 | 37.59 | 37.61 |
| isic | 56.10 | 55.79 | 56.03 | 56.25 | 56.83 |
| suim | 54.60 | 57.82 | 57.42 | 57.28 | 57.77 |
| isaid-f0 | 60.80 | 61.12 | 61.29 | 61.54 | 61.24 |
| isaid-f1 | 39.60 | 41.14 | 41.93 | 42.33 | 42.57 |
| isaid-f2 | 53.80 | 54.70 | 54.67 | 55.00 | 55.17 |
| lung | 78.90 | 78.89 | 78.89 | 81.00 | 81.64 |

## 2. 圖片：論文沒測過的 5 個資料集（參數沿用，未調參）

| 資料集 | 原版 | + Self-Support | + 洩漏閘門 |
|---|---|---|---|
| pascal5i | 67.8 | 73.8 | 73.2 |
| deepglobe | 47.5 | 49.2 | 49.1 |
| fss1000 | 86.0 | 86.6 | 86.3 |
| perseg | 92.7 | 93.5 | 92.6 |
| kvasir | 56.8 | 56.6 | 56.6 |
| **平均** | **70.2** | **71.9** | **71.6** |

## 3. 圖片：其他所有實驗群組（開發過程）

同一群組的所有 fold 平均。設定的完整欄位見 `image_runs.csv`。`data_root = data` 的是早期用 HF 有損壓縮 COCO 的結果（見 dataset.md 的警告），**不能和主表比較**。

| 群組 | 筆數 | 平均 mIoU | data_root | CRF | 題數上限 | 主要設定 | 說明 |
|---|---|---|---|---|---|---|---|
| base | 22 | 44.67 | data | False | 1000 | cluster_method=scipy, model_size=large | 早期：原版（HF 有損 COCO） |
| basecrf | 8 | 53.13 | data | True | 全部 | cluster_method=scipy, model_size=large | 早期：原版 + CRF |
| bench-orig | 1 | 56.65 | data | False | 200 | cluster_method=dense, model_size=large |  |
| bench-orig-crf | 1 | 57.21 | data | True | 200 | cluster_method=dense, model_size=large |  |
| bench-pooled | 1 | 57.87 | data | False | 200 | cluster_method=pooled, model_size=large |  |
| bench-pooled-ss | 1 | 57.61 | data | False | 200 | self_support=0.5, cluster_method=pooled, model_size=large |  |
| bench-scipy | 1 | 56.65 | data | False | 200 | cluster_method=scipy, model_size=large |  |
| bench-scipy-ss | 1 | 59.15 | data | False | 200 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| bench-scipy-ss-crf | 1 | 59.81 | data | True | 200 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| ext-gate | 8 | 72.20 | data_ref | True | 全部 | self_support=0.5, ss_max_ref_drop=0.1, cluster_method=dense, model_size=large | 新資料集：SS + 閘門 |
| ext-orig | 8 | 69.26 | data_ref | True | 全部 | cluster_method=dense, model_size=large | 新資料集：原版 |
| ext-ss | 8 | 72.63 | data_ref | True | 全部 | self_support=0.5, cluster_method=dense, model_size=large | 新資料集：SS |
| flip | 1 | 53.78 | data | False | 全部 | cluster_method=scipy, model_size=large |  |
| k5-max-pooled-f0 | 1 | 64.44 | data | False | 全部 | cluster_method=scipy, model_size=large |  |
| k5-max-vote-f0 | 1 | 63.61 | data | False | 全部 | cluster_method=scipy, model_size=large |  |
| k5-max-vote-f1 | 1 | 66.44 | data | False | 全部 | cluster_method=scipy, model_size=large |  |
| k5-mean-pooled-f0 | 1 | 64.95 | data | False | 全部 | cluster_method=scipy, model_size=large |  |
| k5-mean-pooled-f1 | 1 | 65.83 | data | False | 全部 | cluster_method=scipy, model_size=large |  |
| k5-mean-vote-f0 | 1 | 63.92 | data | False | 全部 | cluster_method=scipy, model_size=large |  |
| k5-mean-vote-f1 | 1 | 67.21 | data | False | 全部 | cluster_method=scipy, model_size=large |  |
| k5-mean-vote-f2 | 1 | 64.28 | data | False | 全部 | cluster_method=scipy, model_size=large |  |
| k5-mean-vote-f3 | 1 | 62.39 | data | False | 全部 | cluster_method=scipy, model_size=large |  |
| k5ss-pooledbw-f0 | 1 | 66.47 | data | False | 全部 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| k5ss-pooledbw-f1 | 1 | 66.58 | data | False | 全部 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| k5ss-vote-f0 | 1 | 64.70 | data | False | 全部 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| k5ss-vote-f1 | 1 | 67.17 | data | False | 全部 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| k5ss-vote-f2 | 1 | 64.41 | data | False | 全部 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| k5ss-vote-f3 | 1 | 63.17 | data | False | 全部 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| pooled | 9 | 51.78 | data | False | 全部 | cluster_method=pooled, model_size=large | 早期：池化分群（加速） |
| pooledflip | 1 | 52.34 | data | False | 全部 | cluster_method=pooled, model_size=large |  |
| pooledss | 26 | 45.50 | data | False | 全部 | self_support=0.5, cluster_method=pooled, model_size=large | 早期：池化分群 + SS |
| prof-fast | 1 | 56.65 | data | False | 200 | cluster_method=dense, model_size=large |  |
| prof-grid | 1 | 29.91 | data | False | 200 | cluster_method=grid, model_size=large |  |
| prof-orig | 1 | 56.65 | data | False | 200 | cluster_method=dense, model_size=large |  |
| prof-pooled | 1 | 57.87 | data | False | 200 | cluster_method=pooled, model_size=large |  |
| prof-scipy | 1 | 56.65 | data | False | 200 | cluster_method=scipy, model_size=large |  |
| ref-iprop | 28 | 50.04 | data_ref | True | 全部 | self_support=0.5, ss_max_ref_drop=0.1, tau_select=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8], intra_prop_w=0.7, cluster_method=dense, model_size=large | 最終方法（主表） |
| ref-orig | 28 | 48.00 | data_ref | True | 全部 |  | 官方程式重跑（主表） |
| ref-split | 28 | 50.19 | data_ref | True | 全部 | self_support=0.5, ss_max_ref_drop=0.1, tau_select=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8], intra_prop_w=0.7, cluster_method=dense, model_size=large |  |
| ref-ss | 28 | 48.50 | data_ref | True | 全部 | self_support=0.5, cluster_method=dense, model_size=large | 只用 SS（主表） |
| ref-ssa | 28 | 48.56 | data_ref | True | 全部 | self_support=0.5, cluster_method=dense, model_size=large | SS 變體：--ss-area0 0.05（未採用；result.json 未記錄此參數） |
| ref-ssgate | 28 | 48.93 | data_ref | True | 全部 | self_support=0.5, ss_max_ref_drop=0.1, cluster_method=dense, model_size=large | SS + 閘門（主表） |
| ref-tsel | 28 | 49.87 | data_ref | True | 全部 | self_support=0.5, ss_max_ref_drop=0.1, tau_select=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8], cluster_method=dense, model_size=large | + 選 τ（主表） |
| scipy | 4 | 55.98 | data | False | 全部 | cluster_method=scipy, model_size=large | scipy 分群（與 sklearn 相同、較快） |
| seed1-base | 16 | 48.65 | data | False | 全部 | cluster_method=scipy, model_size=large, seed=1 | 換隨機種子（seed 1） |
| seed1-ss | 16 | 50.56 | data | False | 全部 | self_support=0.5, cluster_method=scipy, model_size=large, seed=1 | 換隨機種子（seed 1）+ SS |
| seed2-base | 8 | 53.12 | data | False | 全部 | cluster_method=scipy, model_size=large, seed=2 | seed 2 |
| seed2-ss | 8 | 54.43 | data | False | 全部 | self_support=0.5, cluster_method=scipy, model_size=large, seed=2 | seed 2 + SS |
| ss | 26 | 47.50 | data | False | 全部 | self_support=0.5, cluster_method=scipy, model_size=large | 早期：SS |
| sscrf | 8 | 55.68 | data | True | 全部 | self_support=0.5, cluster_method=scipy, model_size=large | 早期：SS + CRF |
| ssg | 26 | 47.05 | data | False | 全部 | self_support=0.5, cluster_method=scipy, model_size=large | 早期：SS 變體 |
| t2-base-cocotrn0 | 1 | 58.92 | data_ref | False | 500 | cluster_method=scipy, model_size=large |  |
| t2-base-cocotrn1 | 1 | 55.92 | data_ref | False | 500 | cluster_method=scipy, model_size=large |  |
| t2-base-lvistrn0 | 1 | 20.88 | data_ref | False | 500 | cluster_method=scipy, model_size=large |  |
| t2-base-lvistrn1 | 1 | 20.50 | data_ref | False | 500 | cluster_method=scipy, model_size=large |  |
| t2-ss-cocotrn0 | 1 | 59.46 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ss-cocotrn1 | 1 | 56.25 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ss-lvistrn0 | 1 | 21.20 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ss-lvistrn1 | 1 | 20.22 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssa02-cocotrn0 | 1 | 59.19 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssa02-cocotrn1 | 1 | 56.08 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssa02-lvistrn0 | 1 | 21.14 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssa02-lvistrn1 | 1 | 20.31 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssa05-cocotrn0 | 1 | 59.32 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssa05-cocotrn1 | 1 | 56.55 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssa05-lvistrn0 | 1 | 21.16 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssa05-lvistrn1 | 1 | 20.51 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssg3-cocotrn0 | 1 | 59.06 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssg3-cocotrn1 | 1 | 55.92 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssg3-lvistrn0 | 1 | 20.98 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssg3-lvistrn1 | 1 | 20.38 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssref0-cocotrn0 | 1 | 59.46 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssref0-cocotrn1 | 1 | 56.25 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssref05-cocotrn0 | 1 | 59.46 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssref05-cocotrn1 | 1 | 56.25 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssref05-lvistrn1 | 1 | 20.22 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssref10-cocotrn0 | 1 | 59.46 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssref10-cocotrn1 | 1 | 56.25 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssref20-cocotrn0 | 1 | 59.46 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssref20-cocotrn1 | 1 | 55.93 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssref20-lvistrn0 | 1 | 21.20 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssref20-lvistrn1 | 1 | 20.22 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssref30-cocotrn0 | 1 | 58.37 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssref30-cocotrn1 | 1 | 55.92 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssref30-lvistrn0 | 1 | 21.10 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssref30-lvistrn1 | 1 | 20.25 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssref40-cocotrn0 | 1 | 58.19 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssref40-cocotrn1 | 1 | 56.37 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssref40-lvistrn0 | 1 | 21.03 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t2-ssref40-lvistrn1 | 1 | 20.38 | data_ref | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large |  |
| t4-gate10-cocotrn0 | 1 | 60.27 | data_ref | False | 500 | self_support=0.5, ss_max_ref_drop=0.1, cluster_method=scipy, model_size=large |  |
| tune-L18-trn0 | 1 | 39.14 | data | False | 500 | cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-L20-trn0 | 1 | 47.38 | data | False | 500 | cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-crf-trn0 | 1 | 58.00 | data | True | 500 | cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-crf-trn1 | 1 | 56.11 | data | True | 500 | cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-dense-flip-trn0 | 1 | 58.39 | data | False | 500 | cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-dense-flip-trn1 | 1 | 56.52 | data | False | 500 | cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-dense-t0.60-trn0 | 1 | 57.53 | data | False | 500 | cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-dense-t0.60-trn1 | 1 | 55.39 | data | False | 500 | cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-pamr320-trn0 | 1 | 56.77 | data | False | 500 | cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-pamr320-trn1 | 1 | 54.76 | data | False | 500 | cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-pamr512-trn0 | 1 | 57.54 | data | False | 500 | cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-pamr512-trn1 | 1 | 55.63 | data | False | 500 | cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-pooled-t0.50-trn0 | 1 | 55.52 | data | False | 500 | cluster_method=pooled, model_size=large | 訓練題調參（trn） |
| tune-pooled-t0.50-trn1 | 1 | 50.42 | data | False | 500 | cluster_method=pooled, model_size=large | 訓練題調參（trn） |
| tune-pooled-t0.55-trn0 | 1 | 55.79 | data | False | 500 | cluster_method=pooled, model_size=large | 訓練題調參（trn） |
| tune-pooled-t0.55-trn1 | 1 | 53.79 | data | False | 500 | cluster_method=pooled, model_size=large | 訓練題調參（trn） |
| tune-pooled-t0.60-trn0 | 1 | 56.72 | data | False | 500 | cluster_method=pooled, model_size=large | 訓練題調參（trn） |
| tune-pooled-t0.60-trn1 | 1 | 54.95 | data | False | 500 | cluster_method=pooled, model_size=large | 訓練題調參（trn） |
| tune-pooled-t0.65-trn0 | 1 | 56.01 | data | False | 500 | cluster_method=pooled, model_size=large | 訓練題調參（trn） |
| tune-pooled-t0.65-trn1 | 1 | 54.76 | data | False | 500 | cluster_method=pooled, model_size=large | 訓練題調參（trn） |
| tune-pooled-t0.70-trn0 | 1 | 56.39 | data | False | 500 | cluster_method=pooled, model_size=large | 訓練題調參（trn） |
| tune-ss0.2-trn0 | 1 | 58.77 | data | False | 500 | self_support=0.2, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ss0.2-trn1 | 1 | 56.58 | data | False | 500 | self_support=0.2, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ss0.3-trn0 | 1 | 59.78 | data | False | 500 | self_support=0.3, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ss0.3-trn1 | 1 | 56.67 | data | False | 500 | self_support=0.3, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ss0.3flip-trn0 | 1 | 60.16 | data | False | 500 | self_support=0.3, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ss0.3flip-trn1 | 1 | 57.35 | data | False | 500 | self_support=0.3, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ss0.3pooled-trn0 | 1 | 57.74 | data | False | 500 | self_support=0.3, cluster_method=pooled, model_size=large | 訓練題調參（trn） |
| tune-ss0.3pooled-trn1 | 1 | 56.08 | data | False | 500 | self_support=0.3, cluster_method=pooled, model_size=large | 訓練題調參（trn） |
| tune-ss0.4-trn0 | 1 | 60.17 | data | False | 500 | self_support=0.4, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ss0.4-trn1 | 1 | 56.63 | data | False | 500 | self_support=0.4, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ss0.5-trn0 | 1 | 60.21 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ss0.5-trn1 | 1 | 56.58 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ss0.5x2-trn0 | 1 | 59.69 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ss0.5x2-trn1 | 1 | 56.86 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ss0.7-trn0 | 1 | 59.89 | data | False | 500 | self_support=0.7, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ss0.7-trn1 | 1 | 56.89 | data | False | 500 | self_support=0.7, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ss1280-trn0 | 1 | 60.24 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssa0.15-trn0 | 1 | 57.69 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssa0.25-trn0 | 1 | 58.76 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssad0.2-0.75-trn0 | 1 | 60.11 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssad0.2-0.85-trn0 | 1 | 60.01 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssbg0-trn0 | 1 | 60.11 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssbg0.05-trn0 | 1 | 60.14 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssbg0.1-trn0 | 1 | 60.16 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssens4to8-trn0 | 1 | 60.38 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssens567-trn0 | 1 | 60.40 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssens567-trn1 | 1 | 56.69 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssens5to7x5-trn0 | 1 | 60.32 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-sserode1-trn0 | 1 | 60.21 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssgate16-trn0 | 1 | 60.13 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssgate16-trn1 | 1 | 56.64 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssgate64-trn0 | 1 | 59.55 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssguard2-trn0 | 1 | 59.25 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssguard2-trn1 | 1 | 56.21 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssguard3-trn0 | 1 | 60.27 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssguard3-trn1 | 1 | 56.99 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssguard4-trn0 | 1 | 59.90 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssguard4-trn1 | 1 | 57.10 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssintra-trn0 | 1 | 59.81 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssintra-trn1 | 1 | 56.71 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-sspm-trn0 | 1 | 60.36 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-sspm-trn1 | 1 | 56.68 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-sspmw-trn0 | 1 | 60.63 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-sspmw-trn1 | 1 | 56.68 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-sspmwflip-trn0 | 1 | 60.40 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-sspmwflip-trn1 | 1 | 57.15 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssw-trn0 | 1 | 60.37 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| tune-ssw-trn1 | 1 | 56.69 | data | False | 500 | self_support=0.5, cluster_method=scipy, model_size=large | 訓練題調參（trn） |
| vitb-base | 4 | 51.89 | data | False | 全部 | cluster_method=scipy, model_size=base | ViT-B 骨幹 |
| vitb-ss | 4 | 52.21 | data | False | 全部 | self_support=0.5, cluster_method=scipy, model_size=base | ViT-B + SS |

## 4. MiniVSPW test（J / F，每 fold）

每格是「J（J&F）」。第 1～18 輪的 val 結論是用 J&F 比較的。這裡由存檔的 J、F 重新計算，和 problem_and_solution.md 裡抄錄的值可能差 ±0.1（四捨五入）。

| 版本 | fold 0 | fold 1 | fold 2 | fold 3 | 平均 J | 平均 F | 平均 J&F |
|---|---|---|---|---|---|---|---|
| 原版 INSID3（逐幀） | 49.2（54.9） | 62.9（66.3） | 54.6（58.7） | 60.8（64.3） | 56.9 | 65.2 | 61.1 |
| 逐幀（SS + 閘門 + 選 τ）＝第一遍 | 53.6（59.4） | 65.0（68.6） | 58.1（62.5） | 62.3（66.2） | 59.8 | 68.6 | 64.2 |
| VSS K=5（第 6 輪） | 54.4（59.7） | 66.7（69.9） | 63.5（68.5） | 64.7（69.0） | 62.3 | 71.2 | 66.8 |
| 第一遍，完全照 VIPMT 抽支援幀 | 55.6（61.1） | 65.2（69.2） | 59.7（63.9） | 61.1（64.3） | 60.4 | 68.9 | 64.7 |

## 5. MiniVSPW val（J / F，每 fold）

每格是「J（J&F）」。第 1～18 輪的 val 結論是用 J&F 比較的。這裡由存檔的 J、F 重新計算，和 problem_and_solution.md 裡抄錄的值可能差 ±0.1（四捨五入）。

| 版本 | fold 0 | fold 1 | fold 2 | fold 3 | 平均 J | 平均 F | 平均 J&F |
|---|---|---|---|---|---|---|---|
| 原版 INSID3（逐幀）（只跑部分 fold） | – | 51.0（57.1） | – | – | 51.0 | 63.2 | 57.1 |
| + SS（只跑部分 fold） | – | 53.1（59.0） | – | – | 53.1 | 65.0 | 59.0 |
| + SS + 閘門（只跑部分 fold） | 65.7（70.1） | 52.5（58.5） | – | – | 59.1 | 69.5 | 64.3 |
| 逐幀（SS + 閘門 + 選 τ）＝第一遍 | 65.8（70.3） | 52.5（58.7） | 60.5（65.4） | 60.5（65.4） | 59.8 | 70.1 | 65.0 |
| 第一遍（重跑，確認可重現）（只跑部分 fold） | 65.8（70.3） | 52.5（58.7） | – | – | 59.2 | 69.8 | 64.5 |
| VSS K=1（只跑部分 fold） | – | 54.6（60.7） | – | – | 54.6 | 66.8 | 60.7 |
| VSS K=3（只跑部分 fold） | 66.8（71.1） | 55.7（61.7） | – | – | 61.3 | 71.6 | 66.4 |
| VSS 隨機 3 幀（消融）（只跑部分 fold） | 66.7（70.9） | 50.9（57.4） | – | – | 58.8 | 69.5 | 64.2 |
| VSS K=5（第 6 輪）（只跑部分 fold） | 66.7（71.1） | 56.1（62.4） | – | – | 61.4 | 72.1 | 66.7 |
| VSS K=8（只跑部分 fold） | 66.9（71.4） | 55.4（61.8） | – | – | 61.2 | 72.0 | 66.6 |
| VSS 疊代 2 次（第 7 輪）（只跑部分 fold） | 66.7（71.2） | 57.1（63.1） | – | – | 61.9 | 72.5 | 67.2 |
| VSS 只用影片內參考（第 8 輪）（只跑部分 fold） | 67.0（71.5） | 54.6（61.1） | – | – | 60.8 | 71.9 | 66.3 |
| VSS 整部影片同一 τ（第 11 輪）（只跑部分 fold） | 66.7（71.2） | 55.0（61.3） | – | – | 60.8 | 71.6 | 66.2 |
| VSS 分開原型取最大（第 14 輪）（只跑部分 fold） | 66.7（71.2） | 56.4（62.7） | – | – | 61.6 | 72.3 | 66.9 |

## 6. MiniVSPW：可信幀標籤傳播（第 15、17、18 輪）

這些結果由 `tools/fsvos_propfuse.py` 印在終端機上、沒有自動存檔，這裡是手動抄錄（來源：執行輸出與 docs/problem_and_solution.md 第 15、17、18 輪）。「–」= 當時只記錄了 J&F。J&F 是程式印出的值（由未四捨五入的 J、F 計算）。test 的「只用傳播」已用 `tools/fsvos_visualize.py score` 逐影片重算，加總後 J 63.94，與這裡一致。

| split | fold | 版本 | J | F | J&F | 備註 |
|---|---|---|---|---|---|---|
| val | 0 | VSS（w=0，與第 6 輪相同） | – | – | 71.1 | 第 15 輪 |
| val | 1 | VSS（w=0，與第 6 輪相同） | – | – | 62.4 | 第 15 輪 |
| val | 0 | VSS + 傳播融合 w=0.7 | – | – | 71.6 | 第 15 輪；val 上最好 |
| val | 1 | VSS + 傳播融合 w=0.7 | – | – | 62.8 | 第 15 輪；val 上最好 |
| val | 0 | 只用傳播 w=1（K=5） | 67.7 | 76.6 | 72.2 | 第 15 輪（第 17 輪重跑的對照，J&F 72.2 / 61.8） |
| val | 1 | 只用傳播 w=1（K=5） | 55.4 | 68.1 | 61.8 | 第 15 輪（第 17 輪重跑的對照，J&F 72.2 / 61.8） |
| val | 0 | 前 10 名中互相驗證挑 5 幀 | 67.9 | 76.8 | 72.4 | 第 17 輪 |
| val | 1 | 前 10 名中互相驗證挑 5 幀 | 56.1 | 68.1 | 62.1 | 第 17 輪 |
| val | 0 | 前 20 名中互相驗證挑 5 幀 | 68.0 | 76.5 | 72.2 | 第 17 輪 |
| val | 1 | 前 20 名中互相驗證挑 5 幀 | 54.8 | 68.1 | 61.5 | 第 17 輪 |
| val | 0 | 穩定度前 10 幀，不驗證 | 67.8 | 76.3 | 72.0 | 第 17 輪對照 |
| val | 1 | 穩定度前 10 幀，不驗證 | 55.7 | 67.9 | 61.8 | 第 17 輪對照 |
| val | 0 | + 外部 5 張支援圖當傳播來源 | 67.8 | 76.6 | 72.2 | 第 18 輪 |
| val | 1 | + 外部 5 張支援圖當傳播來源 | 55.7 | 68.2 | 61.9 | 第 18 輪 |
| test | 0 | VSS + 傳播融合 w=0.7 | 54.7 | – | – | 第 15 輪；4 fold 平均 J 63.3 / F 72.4 |
| test | 1 | VSS + 傳播融合 w=0.7 | 66.5 | – | – | 第 15 輪；4 fold 平均 J 63.3 / F 72.4 |
| test | 2 | VSS + 傳播融合 w=0.7 | 65.3 | – | – | 第 15 輪；4 fold 平均 J 63.3 / F 72.4 |
| test | 3 | VSS + 傳播融合 w=0.7 | 66.6 | – | – | 第 15 輪；4 fold 平均 J 63.3 / F 72.4 |
| test | 0 | 只用傳播 w=1（最終方法） | 55.0 | 64.9 | 59.9 | 第 15 輪；4 fold 平均 J 63.9 / F 72.5 |
| test | 1 | 只用傳播 w=1（最終方法） | 67.3 | 73.4 | 70.3 | 第 15 輪；4 fold 平均 J 63.9 / F 72.5 |
| test | 2 | 只用傳播 w=1（最終方法） | 66.1 | 76.0 | 71.1 | 第 15 輪；4 fold 平均 J 63.9 / F 72.5 |
| test | 3 | 只用傳播 w=1（最終方法） | 67.3 | 75.5 | 71.4 | 第 15 輪；4 fold 平均 J 63.9 / F 72.5 |

## 7. MiniVSPW test：每支影片

共 570 段（類別, 影片）。最終方法比改良逐幀好（> +1 J）379 段、差（< −1 J）107 段，其餘持平。和原始 INSID3 比：好 > 5 J 219 段、差 > 5 J 53 段。每支影片的 J = 該影片所有幀 IoU 的平均（和官方「先對類別所有幀平均」的算法不同，只用來比較個別影片）。完整清單見 `fsvos_pervideo_test.csv`。

## 7b. YouTube-VIS 2021（自建 FSVOS fold，J / F）

自建基準（dataset.md §2.8）：數字**不能**和用 2019 版的論文比較，只比較方法之間。每格是「J（F）」。

| 方法 | fold 0 | fold 1 | fold 2 | fold 3 | 平均 J | 平均 F |
|---|---|---|---|---|---|---|
| 原始 INSID3（逐幀） | 64.5（70.0） | 71.4（76.9） | 71.9（75.6） | 77.2（77.4） | 71.2 | 75.0 |
| 我們：改良逐幀 | 66.8（73.2） | 72.7（78.8） | 72.9（77.2） | 78.2（78.6） | 72.6 | 76.9 |
| 我們：最終（可信幀傳播） | 70.2（76.9） | 75.0（81.2） | 75.8（80.6） | 80.2（80.7） | 75.3 | 79.9 |

## 8. DAVIS 2017

共 158 筆，見 `davis_runs.csv`。重點（val，30 支影片，官方 J&F）：原版 61.6 → SS + 閘門 + 位置先驗 62.7 → 互斥分配 + 傳播融合 71.5；DINOv3 標準傳播（短邊 960）75.2 最好。分析見問題 1、2。

## 9. 原始檔案位置（不在 GitHub 上）

| 內容 | 位置 |
|---|---|
| 圖片每次實驗的 log 與 result.json | `output/exp/<run>_<日期>/`、`output/exp/<run>.log` |
| 官方原版程式重跑的 log | `../insid3_official/output/exp/ref-orig-*.log` |
| 創新循環的診斷資料（每題的 IoU、τ、穩定度…） | `output/creative/*.json`、`*.log` |
| MiniVSPW 每幀預測 mask（壓縮） | `output/fsvos/<split><fold>_<版本>/masks/*.npz` |
| MiniVSPW 每支影片分數 | `output/fsvos/pervideo_test.json` |
| DAVIS 預測與標籤圖 | `output/vos/` |
