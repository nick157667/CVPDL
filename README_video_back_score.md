# 影片可信影格的反向比對分數

[專題總覽](README.md) · [方法細節](docs/multi_reference_and_back_score.md)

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

## 2. 影片：用 cycle-semantic 逐幀分割

cycle-semantic 不使用 τ 選擇，所以沒有原本的穩定度。加上 `--back-score` 時，第一遍改記兩個分數，都不看目標影片的標註：

- 穩定度：MG 每個切法和投票結果的平均 IoU
- 反向比對分數：最終遮罩投回參考圖的 soft IoU，多張參考圖取平均

第二遍的 `--score` 可選 `stab`、`back` 或 `stab_back`，請先在驗證類別上決定。長影片若顯示卡記憶體不足，可加 `--feat-batch 2 --feat-cpu`，只影響記憶體用量。`--per-video` 會把每部影片的 J、F 和選中的影格寫成 JSON。

```bash
python tools/fsvos_minivspw.py --split val --fold 0 --back-score --cfg '{"cycle_semantic":true}' \
  --out output/fsvos/val0_cs
python tools/fsvos_propfuse.py --split val --fold 0 --w 1 --score stab_back --feat-batch 2 --feat-cpu \
  --pass1 'output/fsvos/{split}{fold}_cs' --pass2 'output/fsvos/{split}{fold}_cs'
```
