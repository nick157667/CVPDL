# Positional basis

## 1. 修正：positional basis 會隨 random seed 改變

**問題**
- INSID3 的 positional debiasing 會把一張雜訊圖送進 DINOv3，用 SVD 取 500 維「位置子空間」，之後所有特徵都投影到它的正交補空間。
- 官方程式在 `INSID3.__init__` 裡建這個子空間（本 repo 是 `models/insid3.py` 的 `self.positional_basis = self._build_positional_basis(...)`）。這時 encoder 還在 **train mode**，`model.eval()` 是之後才在 `inference_segmentation.py` 呼叫的。
- DINOv3 的 RoPE 在 train mode 下會對 patch 座標做隨機的 shift、jitter、rescale（`dinov3/layers/rope_position_encoding.py` 中的 `if self.training and self.rescale_coords ...`）。所以算出來的位置子空間是隨機的，會隨 `--seed` 改變。

**影響**
- 換 seed 時，除了抽到的 episode 不同，**方法本身（被扣掉的子空間）也變了**。多 seed 的變異裡混了這一項。
- 實測（ViT-L、1024 輸入、500 維）：seed 0 與 seed 1 的子空間重疊度（`‖U0ᵀU1‖²_F / 500`）只有 **0.869**。

**修正**
- 新增 `--basis-eval`：建子空間前把 encoder 切成 eval mode，建完再恢復原狀態。
- 開啟後，兩個 seed 的重疊度是 **1.000**（完全相同）。
- **預設關閉**，所以不加參數時和官方、論文的行為完全一致，現有結果都不受影響。
- **還沒量**：開啟後 mIoU 會變多少。之後補上會更新這份文件。
