# 資料集取得與準備（dataset.md）

本專案用到的所有資料集、取得連結與下載指令。所有資料都放在 repo 根目錄的 `data/` 底下（程式預設 `--data-root data`）。資料集**不**放進 GitHub，請依本文件自行下載。

- 磁碟空間：論文 8 個資料集約 60 GB；加上延伸實驗（VSPW 約 45 GB 壓縮檔 + 解壓）總共約 170 GB。
- 需要的工具：`wget`、`curl`、`unzip`、`gdown`（`pip install gdown==5.2.0`）。Kaggle 資料集需要登入或 Kaggle API token。
- 下面的指令都在 `data/` 目錄下執行：`mkdir -p data && cd data`。

## 總覽

| 資料集 | 用途 | 測試量 | 官方 / 主要來源 | 備註 |
|---|---|---|---|---|
| COCO-20i | 論文主表（一般物體） | 4 folds × 1000 | [cocodataset.org](https://cocodataset.org) + Matcher 切分 | |
| LVIS-92i | 論文主表（長尾、小物體） | 10 folds | COCO 2017 影像 + Matcher 標註 | 與 PACO 共用影像 |
| PACO-Part | 論文主表（部件） | 4 folds | COCO 2017 影像 + Matcher 標註 | |
| PASCAL-Part | 論文主表（部件） | 4 folds | VOC 2010 + Matcher 標註 | |
| ISIC 2018 | 論文主表（皮膚病灶） | 2594 | [ISIC Archive](https://challenge.isic-archive.com/data/#2018) | 需 DR-Adapter 前處理 |
| Chest X-ray | 論文主表（肺） | 704 | [Kaggle](https://www.kaggle.com/datasets/nikhilpandey360/chest-xray-masks-and-labels) | 需 Kaggle 帳號 |
| SUIM | 論文主表（水下） | 1635 | [Kaggle suim-merged](https://www.kaggle.com/datasets/heyoujue/suim-merged) | 需 Kaggle 帳號 |
| iSAID-5i | 論文主表（遙測） | 3 folds | Google Drive（DR-Adapter / INSID3 作者提供） | |
| PASCAL-5i | 延伸（新資料集） | 4 folds × 1000 | VOC 2012 + SBD 增強標註 | 切分檔已在 `datasets/splits/pascal5i/` |
| FSS-1000 | 延伸 | 2400 | Google Drive（HSNet） | 切分檔已在 `datasets/splits/fss/` |
| DeepGlobe | 延伸（衛星） | 600 | Google Drive（PATNet 前處理版） | |
| PerSeg | 延伸（個人化物體） | 176 | Google Drive（PerSAM） | |
| Kvasir-SEG | 延伸（腸鏡息肉） | 600 | [simula.no](https://datasets.simula.no/kvasir-seg/) | |
| DAVIS 2017 | 延伸（影片物件分割） | 30 支影片 | [davischallenge.org](https://davischallenge.org/davis2017/code.html) | 480p |
| VSPW / MiniVSPW | 延伸（小樣本影片分割 FSVOS） | 4 folds | VSPW（HF 鏡像）+ TTI 切分檔 | 官方 480p 版已下架，需自行縮圖 |
| YouTube-VIS 2021 | 延伸（FSVOS，自建 4 folds） | 4 folds（每類最多 100 支查詢影片） | HF 鏡像（royguw/grounding-data + mm-olmo-images） | 官方 CodaLab 已無檔案；2019 版只剩需註冊的鏡像，所以用 2021 版 |

---

## 0. DINOv3 權重（必要）

官方權重：<https://github.com/facebookresearch/dinov3>，需要到 Meta 填表申請，取得下載連結後放到 `pretrain/`：

```bash
mkdir -p pretrain
# 檔名必須是下面這個（models/__init__.py 依檔名載入）
pretrain/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth   # ViT-L/16，主要實驗用
pretrain/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth   # ViT-B/16（選用）
```

**沒有申請到官方權重時**（我們的做法）：timm 在 Hugging Face 上有不需申請的同一份權重，用我們的轉換腳本轉成官方格式。官方 ViT-S/B/L 的 qkv bias 本來就全為 0（timm 原始碼有註明），所以轉換後和官方權重等價。

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download timm/vit_large_patch16_dinov3.lvd1689m --local-dir pretrain_src/large
python tools/convert_timm_dinov3.py large pretrain_src/large/model.safetensors \
    pretrain/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
```

## 0.5 CRF（選用，但論文主表有用）

```bash
git clone https://github.com/netw0rkf10w/CRF.git third_party/CRF
cd third_party/CRF
# RTX 40 系列 + CUDA 13 需要改 setup.py 的架構（CUDA 13 已不支援 sm_70）：
sed -i "s/nvcc_ARCH  = \['-arch=sm_70'\]/nvcc_ARCH  = ['-gencode=arch=compute_89,code=sm_89']/" setup.py
sed -i 's/^nvcc_ARCH += \["-gencode=arch=compute_70.*$/# (sm_70 removed: unsupported by CUDA 13)/' setup.py
python setup.py install
cd ../..
```

（CUDA 12.x + 其他顯卡可以直接照 CRF 官方說明安裝，不用改。`compute_89` 是 RTX 4090；其他顯卡請改成自己的架構。）

---

## 1. 論文的 8 個資料集

以下與 INSID3 官方的 [docs/data.md](docs/data.md) 相同；括號內是我們在下載很慢時改用的鏡像。

### 1.1 COCO-20i

```bash
mkdir -p COCO2014 && cd COCO2014
wget http://images.cocodataset.org/zips/train2014.zip
wget http://images.cocodataset.org/zips/val2014.zip
unzip -q train2014.zip && unzip -q val2014.zip && rm -f *.zip

# 標註（Matcher / INSID3 作者提供）
mkdir -p annotations && cd annotations
gdown --fuzzy https://drive.google.com/file/d/1cwup51kcr4m7v9jO14ArpxKMA4O3-Uge/view
gdown --fuzzy https://drive.google.com/file/d/1PNw4U3T2MhzAEBWGGgceXvYU3cZ7mJL1/view
unzip -q train2014.zip && unzip -q val2014.zip && rm -f *.zip
cd ..

# 切分檔
gdown --fuzzy https://drive.google.com/file/d/1K1UxhUzpjCe1jtgpsEUyrvU8gAlH1ZMy/view
unzip -q splits.zip && rm -f splits.zip
cd ..
```

**下載很慢時**：我們連 `images.cocodataset.org` 的 zip 只有幾百 KB/s，所以改成「只下載有用到的圖片、平行逐張下載」。先列出測試用到的檔名（`urls.txt`，每行像 `val2014/COCO_val2014_000000000042.jpg`），再執行：

```bash
../tools/fetch_coco_official.sh urls.txt 48    # 48 條連線平行下載，可中斷後續傳
```

⚠️ **不要用** Hugging Face 上的 `justram/COCO2014-Images`：它的圖是有損重新壓縮過的（PSNR 約 32–33 dB），而且 `image_id` 是 Karpathy 編號不是 COCO id。我們一開始用它，分數會和論文差 0.5～1 分，後來全部改回官方圖片。

### 1.2 LVIS-92i

```bash
mkdir -p LVIS/coco && cd LVIS/coco
wget http://images.cocodataset.org/zips/train2017.zip
wget http://images.cocodataset.org/zips/val2017.zip
unzip -q train2017.zip && unzip -q val2017.zip && rm -f *.zip
cd ..
gdown --fuzzy https://drive.google.com/file/d/1itJC119ikrZyjHB9yienUPD0iqV12_9y/view
unzip -q lvis.zip && mv lvis/* . && rm -rf lvis lvis.zip
cd ..
```

COCO 2017 的圖片和 COCO 2014 是同一批（同 id、不同檔名）。如果已經有 COCO 2014，可以不用再下載，用我們的腳本建 symlink：

```bash
cd ..   # 回到 repo 根目錄
python tools/link_coco2017.py data/LVIS/lvis_train.pkl data/LVIS/lvis_val.pkl \
    data/PACO-Part/paco/paco_part_train.pkl data/PACO-Part/paco/paco_part_val.pkl
# 會建立 data/coco2017/{train2017,val2017}/<id>.jpg，再把 data/LVIS/coco 連過去：
ln -sfn ../coco2017 data/LVIS/coco
```

### 1.3 PACO-Part

```bash
mkdir -p PACO-Part && cd PACO-Part
ln -sf ../LVIS/coco .          # 和 LVIS 共用 COCO 2017 影像
gdown --fuzzy https://drive.google.com/file/d/1VEXgHlYmPVMTVYd8RkT6-l8GGq0G9vHX/view
unzip -q paco.zip && rm -f paco.zip
cd ..
```

### 1.4 PASCAL-Part

```bash
mkdir -p Pascal-Part && cd Pascal-Part
wget http://host.robots.ox.ac.uk/pascal/VOC/voc2010/VOCtrainval_03-May-2010.tar
# （很慢時的鏡像，MD5 與官方相同）
# wget https://huggingface.co/datasets/csdhbg/PASCAL_VOC_backup_from_JimmyUnleashed/resolve/main/VOCtrainval_03-May-2010.tar
tar -xf VOCtrainval_03-May-2010.tar
gdown --fuzzy https://drive.google.com/file/d/1WaM0VM6I9b3u3v3w-QzFLJI8d3NRumTK/view
unzip -q pascal.zip && mv pascal/* VOCdevkit/VOC2010/
rm -rf pascal.zip pascal VOCtrainval_03-May-2010.tar
cd ..
```

應有 11321 張 `VOCdevkit/VOC2010/JPEGImages`。

### 1.5 ISIC 2018

```bash
mkdir -p ISIC && cd ISIC
wget https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Training_Input.zip
wget https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Training_GroundTruth.zip
# （S3 單一連線很慢時，用我們的平行分段下載：可續傳）
# python ../../tools/range_download.py <上面的 URL> ISIC2018_Task1-2_Training_Input.zip 48
unzip -q ISIC2018_Task1-2_Training_Input.zip
unzip -q ISIC2018_Task1_Training_GroundTruth.zip

# DR-Adapter 前處理：依類別分到 1/ 2/ 3/，縮到 512×512
wget -O class_id.csv https://raw.githubusercontent.com/Matt-Su/DR-Adapter/main/data_util/isic/class_id.csv
python ../../tools/prepare_isic.py class_id.csv ISIC2018_Task1-2_Training_Input
rm -f *.zip class_id.csv
cd ..
```

`tools/prepare_isic.py` 是 DR-Adapter `ISIC_Split.py` 的重寫（邏輯相同）。結果應為 3 個 fold：208 / 1867 / 519 張，共 2594 張。

### 1.6 Chest X-ray（Lung）

需要 Kaggle 帳號：到 <https://www.kaggle.com/settings> 建立 API token（會下載 `kaggle.json`），放到 `~/.kaggle/kaggle.json`。或直接在網頁上按 Download 再把 zip 放進來。

```bash
mkdir -p LungSegmentation && cd LungSegmentation
kaggle datasets download -d nikhilpandey360/chest-xray-masks-and-labels
unzip -q chest-xray-masks-and-labels.zip
mv 'Lung Segmentation'/* . && rm -rf 'Lung Segmentation' data *.zip
cd ..
```

應有 800 張 `CXR_png/`、704 張 `masks/`。

### 1.7 SUIM

```bash
mkdir -p SUIM && cd SUIM
kaggle datasets download -d heyoujue/suim-merged
unzip -q suim-merged.zip && mv suim_merged/* . && rm -rf suim_merged suim-merged.zip
cd ..
```

應有 1635 張影像與 1635 張 mask。

（沒有 Kaggle 帳號時，可以用原始 SUIM 釋出版本自己轉換：`https://huggingface.co/datasets/SatwikKambham/suim/resolve/main/SUIM.zip`，解壓後執行 `python -I tools/prepare_suim.py <解壓目錄> data/SUIM`。但它和論文用的 `suim-merged` 張數略有不同，**主表數字請用 Kaggle 版**。）

### 1.8 iSAID-5i

```bash
mkdir -p iSAID && cd iSAID
gdown --fuzzy https://drive.google.com/file/d/17PQ1iKCbaj2OjwBdCn_VBh09ntI4lxgL/view -O iSAID_5i.zip
unzip -q iSAID_5i.zip && mv iSAID_patches/* .
gdown --fuzzy https://drive.google.com/file/d/1RBmVHXGhEXak2XB4OeCzQj2yswOmuMB2/view
unzip -q splits.zip && rm -rf *.zip iSAID_patches
cd ..
```

應有 6363 張 `val/images/` 與 6363 張 `val/semantic_png/`。

（PerMIS 需要約 119 GB 的 BURST/TAO 原始資料，我們沒有測，作法見官方 [docs/data.md](docs/data.md)。）

---

## 2. 延伸實驗用的新資料集（論文沒測）

### 2.1 PASCAL-5i

```bash
mkdir -p VOC2012 && cd VOC2012
wget http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar
# （鏡像，MD5 = 6cd6e144f989b92b3379bac3b3de84fd，與官方相同）
# wget https://huggingface.co/datasets/csdhbg/PASCAL_VOC_backup_from_JimmyUnleashed/resolve/main/VOCtrainval_11-May-2012.tar
tar -xf VOCtrainval_11-May-2012.tar --strip-components=2     # 取出 VOCdevkit/VOC2012/* 到這裡
# SBD 增強標註（HSNet / PFENet 常用的 SegmentationClassAug）
gdown --fuzzy https://drive.google.com/file/d/10zxG2VExoEZUeyQl_uXga2OWHjGeZaf2/view
unzip -q SegmentationClassAug.zip && rm -f *.zip *.tar
cd ..
```

切分檔（HSNet 的 `val_fold{0..3}.txt`）已放在 `datasets/splits/pascal5i/`。

### 2.2 FSS-1000

```bash
gdown --fuzzy https://drive.google.com/file/d/1Fn-cUESMMF1pQy8Xff-vPQvXJdZoUlP3/view -O FSS-1000.zip
unzip -q FSS-1000.zip && rm -f FSS-1000.zip      # 得到 data/FSS-1000/<類別>/*.jpg, *.png
```

測試類別清單（HSNet 的 `test.txt`）已放在 `datasets/splits/fss/`。

### 2.3 DeepGlobe（PATNet 前處理版）

```bash
gdown --fuzzy https://drive.google.com/file/d/12Dljy04maKIim3mZsR50CEOC3_ROZLCg/view -O deepglobe.zip
unzip -q deepglobe.zip && rm -rf deepglobe.zip __MACOSX    # 得到 data/Deepglobe/{1..6}/test/{origin,groundtruth}
```

原始資料：<https://www.kaggle.com/datasets/balraj98/deepglobe-land-cover-classification-dataset>（我們用的是 PATNet 已切好的版本）。

### 2.4 PerSeg

```bash
gdown --fuzzy https://drive.google.com/file/d/18TbrwhZtAPY5dlaoEqkPa5h08G9Rjcio/view -O PerSeg.zip
unzip -q PerSeg.zip && mv "data 3" PerSeg && rm -f PerSeg.zip   # 得到 data/PerSeg/{Images,Annotations}
```

### 2.5 Kvasir-SEG

```bash
wget https://datasets.simula.no/downloads/kvasir-seg.zip
unzip -q kvasir-seg.zip && rm -f kvasir-seg.zip              # 得到 data/Kvasir-SEG/{images,masks}
```

（官方網站連不上時，可用 HF 鏡像 `kowndinya23/Kvasir-SEG`，但它是 parquet 格式，需要自己把影像與 mask 取出成 `images/*.jpg`、`masks/*.png`。）

### 2.6 DAVIS 2017（480p，半監督影片物件分割）

```bash
mkdir -p DAVIS && cd DAVIS
wget https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip
# （鏡像，內容與官方相同）
# wget https://huggingface.co/datasets/yinloonga/DAVIS_2017/resolve/main/DAVIS-2017-trainval-480p.zip
unzip -q DAVIS-2017-trainval-480p.zip && rm -f *.zip            # 得到 data/DAVIS/DAVIS/{JPEGImages,Annotations,ImageSets}
cd ..
```

評估：`python tools/eval_davis.py gate output/davis_gate --root data/DAVIS/DAVIS --crf`（`orig` = 原版、`ss` = 只用 Self-Support、`gate` = + 洩漏閘門）

### 2.7 VSPW 與 MiniVSPW（小樣本影片物件分割 FSVOS）

MiniVSPW 是 VIPMT（ICCV 2023）提出的 FSVOS 基準，影片來自 VSPW（CVPR 2021）。官方 480p 版的 Google Drive 檔案已刪除，作者的伺服器（`45.77.236.48`）也連不上，所以我們從 HF 鏡像下載完整版，再自己縮成 480p。

```bash
mkdir -p VSPW_download && cd VSPW_download
# 完整版約 45.9 GB（45,879,057,408 bytes），下載後可對照 HF 頁面上的 SHA256
wget -O VSPW_dataset.tar "https://huggingface.co/datasets/yu2hi13/VSPW/resolve/main/VSPW_dataset%20%281%29.tar"
sha256sum VSPW_dataset.tar
mkdir -p ../VSPW_full && tar -xf VSPW_dataset.tar -C ../VSPW_full     # 得到 data/VSPW_full/VSPW/data/<影片>/{origin,mask}
cd ..

# MiniVSPW 切分檔：在 TTI（MSiam/tti_fsvos）的 lists/nminivspw_pascal/
mkdir -p VSPW_lists/nminivspw_pascal && cd VSPW_lists/nminivspw_pascal
B=https://raw.githubusercontent.com/MSiam/tti_fsvos/main/lists/nminivspw_pascal
for s in val test; do for f in 0 1 2 3; do
  wget -q $B/${s}_${f}.txt; wget -q $B/class_${s}_${f}.json
done; done
cd ../../..

# 只把切分檔用到的 309 部影片縮成短邊 480（影像雙線性、標註最近鄰，類別 id 不變）
python tools/prepare_vspw480.py data/VSPW_full/VSPW data/VSPW_480p data/VSPW_lists/nminivspw_pascal
```

評估腳本：

```bash
# 逐幀 INSID3（第一遍）
python tools/fsvos_minivspw.py --split test --fold 0 --root data/VSPW_480p/data \
    --lists data/VSPW_lists/nminivspw_pascal \
    --cfg '{"self_support":0.5,"ss_max_ref_drop":0.1,"tau_select":[0.5,0.55,0.6,0.65,0.7,0.75,0.8]}' \
    --out output/fsvos/test0_tsel
# 從穩定幀做標籤傳播（第二階段）
python tools/fsvos_propfuse.py --split test --fold 0 --root data/VSPW_480p/data \
    --pass1 output/fsvos/test0_tsel --pass2 output/fsvos/test0_tsel --w 1.0
```

注意這三支腳本的預設路徑是 `data_ref/...`（我們機器上的目錄名），用本文件的目錄時請像上面一樣用參數指定。

### 2.8 YouTube-VIS 2021（小樣本影片分割，自建 fold）

FSVOS 論文（DANet、TTI、HPAN、VIPMT）用的是 YouTube-VIS **2019**，但官方下載點（CodaLab）已經沒有檔案。2021 版在 Hugging Face 有完整鏡像（標註 + 影像，不需登入），所以我們用 2021 版自建基準。2021 版的 40 個類別和 2019 版不同（bird 取代 eagle / owl、ape 併入 monkey、刪除 hand、新增 flying disc / squirrel / whale、sedan 改為 car），因此**數字不能和上述論文直接比較**，只用來比較方法之間的差異。

```bash
mkdir -p YouTubeVIS2021_hf/raw && cd YouTubeVIS2021_hf
# 標註（約 180 MB）：解開後得到 video_data/YT-VIS/cache/ytvis_{train,valid,test}.parquet（每幀 COCO RLE mask）
wget https://huggingface.co/datasets/royguw/grounding-data/resolve/main/shards/video_data__YT-VIS/video_data__YT-VIS-00000.tar
tar -xf video_data__YT-VIS-00000.tar && mv video_data/YT-VIS annotations && rm -r video_data
# 影像（約 8 GB）：train 為每部影片一個 MP4（6 fps，與標註逐幀對齊），valid / test 為 JPEG
cd raw
for i in 00000 00001; do
  wget https://huggingface.co/datasets/royguw/mm-olmo-images/resolve/main/shards/YT-VIS/YT-VIS-$i.tar
done
cd ../..

# 轉成與 MiniVSPW 相同的格式（480p，mask 值 = 類別 id），並產生 4 個 fold 的切分檔
#（需要 pyarrow、pycocotools、opencv）
python tools/prepare_ytvis21_fsvos.py --ann data/YouTubeVIS2021_hf/annotations/cache/ytvis_train.parquet \
    --shards data/YouTubeVIS2021_hf/raw --out data/YTVIS21_480p
```

切分規則照 DANet：只用 train split（2,985 部影片，標註公開）；類別 id 1～40 依官方順序（字母序），fold f 測試 (id − 1) mod 4 = f 的 10 個類別；每個（類別, 影片）是一題，5 張支援圖取自同類別的 5 部其他影片。評估時每個類別最多取 100 部查詢影片（`--max-videos 100`，只影響人、車、猴子、狗、熊貓、蜥蜴、鸚鵡、滑板 8 類）。執行：`tools/run_ytvis21_fsvos.sh`。

---

## 3. 最後的目錄結構

```text
insid3/
├── pretrain/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
├── third_party/CRF/                 （選用）
└── data/
    ├── COCO2014/{train2014,val2014,annotations,splits}
    ├── coco2017/{train2017,val2017}  （或直接放在 LVIS/coco）
    ├── LVIS/{coco,lvis_train.pkl,lvis_val.pkl}
    ├── PACO-Part/{coco,paco}
    ├── Pascal-Part/VOCdevkit/VOC2010/
    ├── ISIC/{ISIC2018_Task1-2_Training_Input/{1,2,3},ISIC2018_Task1_Training_GroundTruth}
    ├── LungSegmentation/{CXR_png,masks}
    ├── SUIM/{images,masks}
    ├── iSAID/{val,splits}
    ├── VOC2012/{JPEGImages,SegmentationClassAug,...}
    ├── FSS-1000/<1000 個類別>/
    ├── Deepglobe/{1..6}/
    ├── PerSeg/{Images,Annotations}
    ├── Kvasir-SEG/{images,masks}
    ├── DAVIS/DAVIS/
    ├── VSPW_480p/data/<影片>/{origin,mask}
    ├── VSPW_lists/nminivspw_pascal/
    └── YTVIS21_480p/{data/<影片>/{origin,mask},lists}
```

## 4. 檢查資料有沒有準備對

```bash
# 原版設定跑 COCO fold 0（應約 56～57 mIoU，有 CRF）
python inference_segmentation.py --dataset coco --fold 0 --crf-mask-refinement --exp-name check-coco
# 原版程式碼和我們改過的程式碼在「新選項全關」時輸出應逐像素相同
python tools/check_equivalence.py
```
