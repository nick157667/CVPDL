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

## 3. 影片：分數卡在哪裡（報告 Table `tab:support`）

**問題**　改逐幀分割方法推不動影片分數：逐幀換成 Imp-1+2+3，test 逐幀 J&F +2.2，但傳播後驗證集是 68.3 對 68.2；挑可信影格時再乘上兩種方法遮罩的 IoU（`--agree-from`），驗證集 +0.6、測試集 +0.3（95% 信賴區間 −1.2～+1.2）。

**做法**　第一節的流程完全不動（tau_select + `--score stab_back` + 傳播），只改 5 張支援圖，在 MiniVSPW 驗證類別（fold 0–2，142 題）上比較。

| 支援圖 | J&F | 差 | 95% 信賴區間 |
|---|---:|---:|---|
| 其他影片 5 張（種子 42，預設） | 68.31 | – | – |
| 換一組（種子 43） | 66.90 | −1.41 | −3.41～+0.78 |
| 換一組（種子 44） | 69.92 | +1.62 | −0.57～+4.64 |
| 1 張 | 63.99 | −4.32 | −7.67～−1.26 |
| 3 張 | 68.15 | −0.16 | −2.35～+2.85 |
| 10 張 | 68.97 | +0.66 | −1.13～+3.11 |
| 4 張其他影片 + 1 張查詢影片本身（`--oracle-self`） | 72.98 | +4.67 | +3.31～+6.61 |
| 每題從三組中挑最好的（看標註，上限估計） | 72.25 | +3.94 | +2.36～+6.87 |

- `--oracle-self` 和三組挑最好的都用到標註，是找瓶頸用的對照組，不是方法。`--oracle-self` 的那一格也在評分範圍內（每部影片 33–136 格中的 1 格）。
- 有些類別其他影片不到 10 部（blackboard 只有 1 部），10 張時會重複抽到同一部影片。
- 用 DINOv3 物體特徵算支援圖和查詢影片的相似度，只有 58% 的機會指向分數較高的那組（隨機 50%），所以「像不像」只解釋一部分（`tools/vid_support_sim.py`）。

```bash
bash tools/run_vid_verify.sh          # 種子 43/44、--oracle-self、1/3/10 張；結果寫到 output/vid_cs/VERIFY.md
python tools/vid_cs_eval.py table out.md val 0,1,2 base=output/vid_cs/dump/base_val{f}.json \
  oracle=output/vid_cs/dump/oracle_val{f}.json     # 逐題配對 bootstrap 信賴區間
```

需要第一節的種子 42 結果（`output/fsvos/val{f}_tsel`），以及 `fsvos_propfuse.py --dump` 存下的逐題分數（`output/vid_cs/dump/base_val{f}.json`）。

**其他工具**（都只讀第一遍／第二遍的輸出，不改模型）

| 檔案 | 用途 |
|---|---|
| `tools/fsvos_propfuse.py` 新參數 | `--agree-from`、`--labels-from`、`--labels-mix`（cycle-semantic 實驗）、`--dump`（逐題 J/F）、`--only`、`--save-masks` |
| `tools/vid_cs_eval.py` | 逐題配對 bootstrap 與事先定好的 GO 規則 |
| `tools/vid_verify_eval.py` | 產生 `VERIFY.md`（mask 一致度、逐題變化、支援圖表格） |
| `tools/vid_render.py` | 多列比較的影格圖與 GIF（`--en` 英文標籤） |
| `tools/vid_supports.py`、`tools/vid_support_compare.py` | 畫出某一題用到的支援圖、最好與最差的支援圖組 |
| `tools/vid_support_sim.py` | 支援圖與查詢影片的特徵相似度 |
| `tools/run_vid_*.sh` | 上述實驗的腳本（`PY` 環境變數可指定 Python） |

cycle-semantic 的影片實驗（`run_vid_cs_*.sh`、`run_vid_agree_val.sh`、`run_vid_test_*.sh`）是在 cycle-semantic 用 4 個 τ（0.5–0.8）時跑的；main 目前用 3 個 τ，重跑數字會略有不同。支援圖實驗只用 tau_select，不受影響。
