# 圖片分割逐題結果

兩個目錄記錄同一批 133,943 題，合計 122 個 JSONL（約 23.66 MB）。[實驗設定與方法對照](../README.md) · [各 fold 分數](../fold.csv)

每個檔名中的 s 是 seed，f 是 fold。以 COCO、seed 0、fold 0 為例，配對時先跳過 Local 檔的第一行，再按行讀取並核對前兩欄。識別碼可能重複，請保留原始順序。

- [final_eval/coco_s0_f0.jsonl](final_eval/coco_s0_f0.jsonl) 每行為 `[配對識別碼, 類別 ID, 六組計數, gated, choice]`，沒有標頭。
- [local_only/local_coco_s0_f0.jsonl](local_only/local_coco_s0_f0.jsonl) 第一行為題數 `n` 和評分類別 `classes`，後續每行為 `[配對識別碼, 類別 ID, [[交集, 聯集]]]`，對應 `local_only`。

每組計數是前景的像素交集與聯集。六組計數的順序如下。

| 索引 | fold.csv 欄位 | 方法 |
|---:|---|---|
| 0 | mg | SS + Leak Gate + 多粒度分群 |
| 1 | local_semantic | MG 與單尺度 Local 做語意修正 |
| 2 | cycle | 回投分數最高的候選 |
| 3 | cycle_gate | 額外門檻未通過時保留 MG |
| 4 | cycle_semantic | 首頁採用的 Cycle + Semantic |
| 5 | cycle_semantic_gate | 通過額外門檻時採用 Cycle，否則做語意修正 |

`gated` 表示是否通過額外回投門檻。`choice` 是回投選中的候選編號，−1 表示跳過選擇。0 為 MG，1 為 2×2 Local，2 為固定融合，3–5 為三種面積補償，6–7 為 1×1 和 4×4 融合，8 為多尺度融合。

## 重算分數

從 repo 根目錄執行以下指令，需要 Python 3.10 以上，只使用標準函式庫。

```bash
python3 results/benchmark_2026_12_14/episodes/verify.py
```

程式檢查 SHA-256、兩批資料的逐行配對與題數，再按類別累加交集和聯集，計算各類 IoU 後等權平均，核對 61 個 fold 的七個方法。直接平均每題 IoU 會得到不同結果。原版與 SS + Gate 僅有歷史彙總值，不在上述七個方法內。這批檔案不含圖片、遮罩、特徵或模型權重。
