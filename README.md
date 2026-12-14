# 影片可信影格的反向比對分數，與 cycle-semantic 的延伸測試

這個 branch 只說明 felixhungsv 做的部分，接在 `experiments/local-matching-one-frame` 之後。專題介紹、其他方法、環境和資料準備請看 [main 的 README](https://github.com/nick157667/CVPDL/blob/main/README.md)。

| 做了什麼 | 結果 |
|---|---|
| [影片：挑可信影格時加入反向比對分數](#1-影片挑可信影格時加入反向比對分數) | MiniVSPW 測試集 J&F 68.50 → **70.16** |
| [圖片：cycle-semantic 支援多張參考圖](#2-圖片cycle-semantic-支援多張參考圖) | 5 張參考圖的訓練集上，比 main 最終版：COCO 兩組 +0.3、+1.5，LVIS −0.1 |
| [圖片：cycle-semantic 加圖內傳播的完整測試](#3-圖片cycle-semantic-加圖內傳播的完整測試) | 比只用 cycle-semantic 只多 0.07，**幾乎沒有幫助** |

新功能都是選項，不加選項時行為不變。完整數字、試過但沒有採用的做法和限制在[詳細說明](docs/multi_reference_and_back_score.md)，圖片每次執行的分數在 [cycle_semantic_runs.csv](results/cycle_semantic_runs.csv)。

## 1. 影片：挑可信影格時加入反向比對分數

**問題**　main 最終版先逐幀分割，再挑最穩定的 5 格，把它們的遮罩傳到整部影片。穩定度只代表不同切法的結果一致，所以可能「很穩定但切錯」。

**做法**　把每一格的預測用注意力投回 5 張參考圖，算它和參考圖正確遮罩的 soft IoU，取平均，再乘上穩定度來排名。全程不看目標影片的標註，也不需要訓練。

**結果**　MiniVSPW 測試集，4 個 fold、570 題。方法先用驗證類別決定，測試集只跑一次。

| 方法 | J：fold 0 / 1 / 2 / 3 | J | F | J&F |
|---|---|---:|---:|---:|
| main 最終版（同一個環境重跑） | 55.2 / 68.7 / 65.0 / **67.9** | 64.2 | 72.8 | 68.50 |
| **穩定度 × 反向比對分數** | **59.0** / **70.4** / **66.2** / 67.7 | **65.8** | **74.5** | **70.16** |

- 兩個方法共用同一批第一遍預測，只差在挑哪 5 格。
- J&F 多 1.67，95% 信賴區間 +0.33～+3.01（以影片為單位重抽樣）。
- 進步不平均：fold 3 的 J&F 低 0.39；570 題裡 184 題進步超過 1 分，137 題退步超過 1 分。
- 驗證類別上只多 0.81，信賴區間 −0.01～+1.81。
- 只在 MiniVSPW 測過，還沒跑 YouTube-VIS。
- 表中的分數是用離線程式算的。下面的指令只在 6 部驗證影片上核對過，J 和 F 差 0.1 以內。

```bash
# 第一遍：逐幀分割，並存下反向比對分數
python tools/fsvos_minivspw.py --split val --fold 0 --back-score \
  --cfg '{"self_support":0.5,"ss_max_ref_drop":0.1,"tau_select":[0.5,0.55,0.6,0.65,0.7,0.75,0.8],"tau_stab_q":0.95}' \
  --out output/fsvos/val0_tsel
# 第二遍：用新分數挑 5 格並傳播
python tools/fsvos_propfuse.py --split val --fold 0 --w 1 --score stab_back \
  --pass1 'output/fsvos/{split}{fold}_tsel' --pass2 'output/fsvos/{split}{fold}_tsel'
```

## 2. 圖片：cycle-semantic 支援多張參考圖

楊証淇的 [cycle-semantic](docs/cycle_semantic.md) 原本只接受 1 張參考圖。現在可以用 `--shots N` 給多張：局部匹配把所有參考圖的區塊放在一起投票，回投選擇取各參考圖 soft IoU 的平均。也可以搭配 `--fast-ops`。

只給 1 張時，8 個資料集共 80 題（含 CRF）的輸出和原本逐像素相同。

5 張參考圖，訓練集每組 250 題，不加 CRF（mIoU）：

| 題組 | 原版 | main 最終版 | cycle-semantic | cycle-semantic + 圖內傳播 |
|---|---:|---:|---:|---:|
| COCO fold 0 | 62.3 | 64.3 | 64.6 | **65.4** |
| COCO fold 1 | 63.6 | 65.2 | 66.6 | **67.0** |
| LVIS fold 0 | 12.5 | 13.4 | 13.3 | **13.7** |

LVIS 沒抽到的類別以 0 分計入平均，只能看相對高低。完整測試集還沒跑，也不能和 1 張參考圖的主表比。

```bash
python inference_segmentation.py --dataset coco --fold 0 --shots 5 --cycle-semantic --fast-ops --num-workers 0 --exp-name cyc-5shot
```

## 3. 圖片：cycle-semantic 加圖內傳播的完整測試

把 cycle-semantic 和 main 的圖內傳播（`--intra-prop-w 0.7`）合在一起。兩個都是組員已有的方法，這裡測的是合起來有沒有更好。組合是看測試成績之前用訓練集選的，當時圖內傳播多 0.73。

1 張參考圖、CRF、seed 0、完整測試集（mIoU）：

| 資料集 | 論文 | main 最終版 | 只用 cycle-semantic | 加圖內傳播 |
|---|---:|---:|---:|---:|
| COCO-20i | 57.6 | 58.2 | 59.0 | **59.4** |
| PASCAL-Part | 50.5 | 53.6 | 57.7 | **57.8** |
| PACO-Part | 38.7 | 41.3 | 43.9 | **44.0** |
| SUIM | 54.9 | 57.8 | 59.1 | **59.9** |
| iSAID | 52.1 | 53.0 | 53.7 | **53.9** |
| Chest X-ray | 78.8 | 81.6 | **87.9** | 87.0 |
| LVIS-92i | 41.8 | 43.4 | **45.5** | 45.4 |
| **7 組平均** | 53.5 | 55.6 | 58.11 | **58.18** |

只有最後一欄是這次跑的。「main 最終版」取自 [REPORT.md](REPORT.md) 6.1，「只用 cycle-semantic」取自[楊証淇的 seed 0 成績](results/benchmark_2026_12_14/README.md)，環境不同。

- **進步來自 cycle-semantic，不是圖內傳播。** 加了之後 7 組平均只多 0.07，Chest X-ray 還低 0.95，所以只用 `--cycle-semantic` 就好。
- 另外在同一個環境測了 ISIC、Kvasir-SEG、DeepGlobe、PerSeg、PASCAL-5i 和 FSS-1000，見[詳細說明](docs/multi_reference_and_back_score.md)。

**跑分時要注意：** `--num-workers` 會改變抽到的題目。Kvasir-SEG 和 DeepGlobe 用 0 個和 2 個讀檔程序抽到的 600 題沒有一題相同。要和主表比，請用預設的 0。

## 修改的檔案

| 檔案 | 內容 |
|---|---|
| `models/local_matching.py` | 多張參考圖、`back_projection_iou` |
| `models/insid3.py` | `back_score` 選項、多張參考圖、`--fast-ops` |
| `opts.py` | `--cycle-semantic` 的說明文字 |
| `tools/fsvos_minivspw.py` | `--back-score` |
| `tools/fsvos_propfuse.py` | `--score stab_back` |
| `tests/test_cycle_semantic.py` | 多張參考圖的測試 |

```bash
python -m unittest discover -s tests -v
```
