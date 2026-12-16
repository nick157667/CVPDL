# CVPDL 期末專題｜從單張參考圖到影片分割

給模型一張圈出物件的參考圖，它能在另一張圖中找出同類物件嗎？我們以 [INSID3](https://arxiv.org/abs/2603.28480) 為基礎，固定 DINOv3 權重，研究如何利用目標圖本身的特徵，補回漏掉的區域並減少背景誤判。

[圖片方法與選參](docs/cycle_semantic.md) · [資料與權重](dataset.md) · [原版說明](README_original.md)

## 從分群到局部匹配

| 步驟 | 要處理的問題 | 做法 |
|---|---|---|
| Self-Support（SS） | 參考圖和目標圖中的物件外觀不同 | 對第一次預測的前景取平均特徵，與參考前景各占一半，重新聚合分群。 |
| Leak Gate | 第二次預測可能把背景也納入 | 若新增區域和參考物件的相似度比原區域低超過 0.1，就退回第一次預測。 |
| Multi-Granularity（MG） | 固定分群尺度容易漏掉細節或合併相鄰物件 | 在同一棵分群樹上取 τ = 0.6、0.7、0.8。每個 patch 至少兩票才保留為前景。 |
| Local Matching | 單一平均特徵容易掩蓋局部差異 | 在參考圖各區塊分別建立前景與背景原型，依面積和特徵相似度投票。 |
| Cycle Consistency | 不知道哪個尺度或融合方式適合當前圖片 | 將九張候選遮罩分別投回參考圖，選出與已知標註 soft IoU 最高的一張。 |
| Semantic Refinement | 回投得分高的遮罩仍可能切錯 | 用 MG 和選中遮罩一致的前景與背景建立目標圖原型，只重新判斷兩者分歧的位置。 |

## 圖片端設定

本版以 COCO-20i train fold 0 的 250 題決定 MG、Local Matching 和 Cycle 的參數。固定設定後，在 COCO train fold 1 與 LVIS train fold 0 各檢查 250 題。三組均使用 seed 0、單張參考圖，選參與檢查時關閉 CRF。

| 開發資料 mIoU (%) | MG | MG + Local + Cycle + Semantic |
|---|---:|---:|
| COCO train fold 1 | 59.07 | 60.15 |
| LVIS train fold 0 | 45.35 | 45.83 |

[選參範圍與評估限制](docs/cycle_semantic.md) · [開發集數據](results/image_development.json)

## 執行單張參考圖分割

請先依[環境安裝說明](README_original.md)和[資料指南](dataset.md)準備權重、資料與 CRF。下列指令使用固定設定，預設資料目錄為 `data`。

```bash
# Bash，從 repo 根目錄執行
common=(--basis-eval --fast-ops --cluster-method scipy --dataset coco --fold 0 --seed 0 --shots 1 --crf-mask-refinement --num-workers 0)
ss=(--self-support 0.5 --ss-max-ref-drop 0.1)
python inference_segmentation.py "${common[@]}" --exp-name original
python inference_segmentation.py "${common[@]}" "${ss[@]}" --exp-name ss-gate
python inference_segmentation.py "${common[@]}" "${ss[@]}" --tau-ensemble 0.6 0.7 0.8 --exp-name mg
python inference_segmentation.py "${common[@]}" --cycle-semantic --exp-name cycle-semantic
```

`--cycle-semantic` 已內建 SS、Leak Gate、MG 和局部匹配。單獨的 `--local-matching` 會直接用局部投票取代分群，兩個選項互斥。局部投票溫度為 0.075，MG 融合權重為 2.0，回投溫度為 0.045。

## 影片延伸

**自動傳播**　從其他影片取得五張有標註的參考圖，先逐幀分割，再依分群穩定度挑出最多五幀，將其預測沿相似的 patch 傳到全片。下圖下排由左至右為標註、原版逐幀、改良逐幀與傳播結果。

![船隻分割的逐幀與傳播結果](outputs/report/fsvos/ship_or_boat_506_XmnmK7k8TkY.gif)

| 資料集（J / F） | 原版逐幀 | 可信幀傳播 |
|---|---:|---:|
| MiniVSPW | 56.9 / 65.2 | 63.9 / 72.5 |
| YouTube-VIS 2021 自訂四折 | 71.2 / 75.0 | 75.3 / 79.9 |

**代表幀選擇**　若能多標一幀，系統會推薦前景外觀與全片最相似的影格，再把修正結果傳給其他幀。在 YouTube-VIS 2021 的 16 部影片、三組參考圖上，用真實遮罩模擬標註，排除該幀後平均 J&F 提升 6.38 點。隨機多標一幀也提升 5.19 點，兩者都包含人工標註的收益。[選幀指令、配對比較與限制](results/local_one_frame/README.md)

**反向比對分數與多張參考圖**　挑可信影格時，除了分群穩定度，再加入「把預測投回參考圖」的分數（`--back-score`、`--score stab_back`，預設關閉）；cycle-semantic 也支援多張參考圖，並可用於影片逐幀分割。[說明](README_video_back_score.md) · [詳細數據](docs/multi_reference_and_back_score.md)

## 來源與引用

本專題從 [visinf/INSID3](https://github.com/visinf/INSID3/tree/0c165a1) 延伸，保留[原作者說明與論文引用格式](README_original.md)及[授權條款](LICENSE)。資料集、權重、逐題遮罩與原始日誌未收錄於此 repo。
