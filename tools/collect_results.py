"""Collect every experiment result of the project into one place: results/.

    python tools/collect_results.py            (run from insid3/)

Writes
  results/README.md               index + all main tables (generated, do not edit by hand)
  results/image_runs.csv          every image run (one row per run x dataset fold)
  results/image_main.csv          main 8-benchmark table per method and fold
  results/fsvos_runs.csv          every MiniVSPW run (per fold, J / F, per class)
  results/fsvos_propagation.csv   label-propagation results (rounds 15, 17, 18)
  results/fsvos_pervideo_test.csv per-video J of the final method on the MiniVSPW test set
  results/davis_runs.csv          DAVIS 2017 runs
Sources: output/**/result.json, ../insid3_official/output/exp/*.log, output/fsvos/*/summary.json,
output/fsvos/pervideo_test.json, results/fsvos_propagation.json (hand-recorded), output/vos/**.json.
"""
import csv, glob, json, os, re

OUT = 'results'
os.makedirs(OUT, exist_ok=True)
DATASETS = ['coco', 'lvis', 'pascal', 'paco', 'isic', 'suim', 'isaid', 'lung']
DNAME = {'coco': 'COCO-20i', 'lvis': 'LVIS-92i', 'pascal': 'PASCAL-Part', 'paco': 'PACO-Part', 'isic': 'ISIC',
         'suim': 'SUIM', 'isaid': 'iSAID', 'lung': 'Chest X-ray'}
EXTRA = ['pascal5i', 'deepglobe', 'fss1000', 'perseg', 'kvasir']
PAPER = {'coco': 57.6, 'lvis': 41.8, 'pascal': 50.5, 'paco': 38.7, 'isic': 54.4, 'suim': 54.9, 'isaid': 52.1, 'lung': 78.8}
# main methods, all under the authors' environment, official data (data_ref), CRF, full test episodes
MAIN = [('ref-orig', '原版（官方程式重跑）'), ('ref-ss', '+ Self-Support'), ('ref-ssgate', '+ 洩漏閘門'),
        ('ref-tsel', '+ 穩定性選 τ（第 2 輪）'), ('ref-iprop', '+ 圖內標籤傳播（第 16 輪）＝最終')]
EXTRA_MAIN = [('ext-orig', '原版'), ('ext-ss', '+ Self-Support'), ('ext-gate', '+ 洩漏閘門')]
KEYS = ['self_support', 'ss_max_ref_drop', 'tau_select', 'tau_stab_q', 'intra_prop_w', 'tau', 'merge_thresh',
        'crf_mask_refinement', 'cluster_method', 'model_size', 'image_size', 'shots', 'seed', 'max_episodes',
        'data_root', 'coco_split', 'tta_flip', 'pamr', 'kshot_proto', 'kshot_backward']


def split_name(run):
    """'ref-tsel-lvis-f3' -> ('ref-tsel', 'lvis', 3); 'ext-gate-pascal5i-f1' -> ('ext-gate', 'pascal5i', 1)."""
    m = re.match(r'(.+?)-(coco|lvis|pascal5i|pascal|paco|isaid|isic|lung|suim|fss1000|fss|deepglobe|perseg|kvasir|permis)'
                 r'(?:-f(\d+))?(?:-.*)?$', run)
    if not m:
        return run, '', None
    return m.group(1), m.group(2), int(m.group(3)) if m.group(3) else None


# ---------------- image runs ----------------
rows = []
for r in sorted(glob.glob('output/**/result.json', recursive=True)):
    d = json.load(open(r)); a = d['args']
    run = re.sub(r'_\d{4}_\d{4}$', '', os.path.basename(os.path.dirname(r)))
    group, ds, fold = split_name(run)
    rows.append({'run': run, 'group': group, 'dataset': a.get('dataset', ds), 'fold': a.get('fold') if fold is not None else '',
                 'miou': round(d['miou'], 2), 'episodes': d.get('episodes', ''),
                 'latency_ms': round(d['latency_ms'], 1) if d.get('latency_ms') == d.get('latency_ms') and d.get('latency_ms') else '',
                 **{k: json.dumps(a.get(k)) if isinstance(a.get(k), list) else a.get(k) for k in KEYS},
                 'source': r})
for lg in sorted(glob.glob('../insid3_official/output/exp/*.log')):      # unmodified official code
    m = re.search(r'^mIoU = ([\d.]+)', open(lg).read(), re.M)
    if not m:
        continue
    run = os.path.basename(lg)[:-4]
    group, ds, fold = split_name(run)
    rows.append({'run': run, 'group': group, 'dataset': {'pascal': 'pascal_part', 'paco': 'paco_part'}.get(ds, ds),
                 'fold': fold if fold is not None else '', 'miou': float(m.group(1)), 'episodes': '', 'latency_ms': '',
                 **{k: '' for k in KEYS}, 'data_root': 'data_ref', 'crf_mask_refinement': True,
                 'source': lg.replace('../', 'final_project/')})
with open(f'{OUT}/image_runs.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

by = {}
for r in rows:
    _, ds, fold = split_name(r['run'])
    by.setdefault(r['group'], {})[(ds, fold)] = r['miou']


def ds_mean(g, ds):
    v = [x for (d, _), x in by.get(g, {}).items() if d == ds]
    return sum(v) / len(v) if v else None


md = ['# 所有實驗數據總表', '',
      '> 由 `python tools/collect_results.py` 自動產生，**不要手動修改**；重跑腳本即可更新。',
      '> 每一輪實驗的動機、分析與結論見 [../docs/problem_and_solution.md](../docs/problem_and_solution.md)，方法說明見 [../REPORT.md](../REPORT.md)。', '',
      '## 檔案', '',
      '| 檔案 | 內容 |', '|---|---|',
      '| [image_main.csv](image_main.csv) | 圖片主表：5 個方法 × 28 個 fold |',
      f'| [image_runs.csv](image_runs.csv) | **所有**圖片實驗（{len(rows)} 筆），含完整設定欄位與原始結果檔路徑 |',
      '| [fsvos_runs.csv](fsvos_runs.csv) | MiniVSPW 所有版本（val / test，每 fold 的 J、F、各類別） |',
      '| [fsvos_propagation.csv](fsvos_propagation.csv) | 可信幀標籤傳播（第 15、17、18 輪） |',
      '| [fsvos_pervideo_test.csv](fsvos_pervideo_test.csv) | MiniVSPW test 每支影片的 J（原始 INSID3、改良逐幀、最終方法） |',
      '| [fsvos_ytvis21_runs.csv](fsvos_ytvis21_runs.csv) | YouTube-VIS 2021（自建 FSVOS fold）各方法、每 fold、每類別 |',
      '| [davis_runs.csv](davis_runs.csv) | DAVIS 2017 所有版本 |',
      '| [creative_loop.md](creative_loop.md) | 創新循環 18 輪的訓練題 / val 數字 |', '']

# main table
md += ['## 1. 圖片：論文的 8 個資料集（mIoU，完整測試集，作者環境、官方資料、CRF）', '',
       '| 資料集 | 論文 | ' + ' | '.join(n for _, n in MAIN) + ' |', '|---|---|' + '---|' * len(MAIN)]
avgs = {g: [] for g, _ in MAIN}
for ds in DATASETS:
    cells = []
    for g, _ in MAIN:
        v = ds_mean(g, ds); avgs[g].append(v)
        cells.append(f'{v:.2f}' if v is not None else '–')
    md.append(f'| {DNAME[ds]} | {PAPER[ds]} | ' + ' | '.join(cells) + ' |')
md.append('| **平均** | 53.6 | ' + ' | '.join(f'**{sum(v) / len(v):.2f}**' if None not in v else '–' for v in avgs.values()) + ' |')
md += ['', '（每一欄都包含左邊所有改動。資料集分數 = 各 fold 平均；平均 = 8 個資料集平均。報告中的數字是這裡四捨五入到 1 位小數。官方原版的 log 只印到 1 位小數，所以原版欄位的平均可能和報告差 0.05。）', '',
       '### 1.1 每個 fold', '', '| fold | ' + ' | '.join(g for g, _ in MAIN) + ' |', '|---|' + '---|' * len(MAIN)]
main_rows = []
for ds in DATASETS:
    folds = sorted({f for (d, f) in by.get('ref-iprop', {}) if d == ds}, key=lambda x: -1 if x is None else x)
    for fo in folds:
        vals = [by.get(g, {}).get((ds, fo)) for g, _ in MAIN]
        name = ds + ('' if fo is None else f'-f{fo}')
        md.append(f'| {name} | ' + ' | '.join(f'{v:.2f}' if v is not None else '–' for v in vals) + ' |')
        main_rows.append({'dataset': ds, 'fold': '' if fo is None else fo, **{g: v for (g, _), v in zip(MAIN, vals)}})
with open(f'{OUT}/image_main.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(main_rows[0])); w.writeheader(); w.writerows(main_rows)

md += ['', '## 2. 圖片：論文沒測過的 5 個資料集（參數沿用，未調參）', '',
       '| 資料集 | ' + ' | '.join(n for _, n in EXTRA_MAIN) + ' |', '|---|' + '---|' * len(EXTRA_MAIN)]
ea = {g: [] for g, _ in EXTRA_MAIN}
for ds in EXTRA:
    vals = [ds_mean(g, ds) for g, _ in EXTRA_MAIN]
    for (g, _), v in zip(EXTRA_MAIN, vals):
        ea[g].append(v)
    md.append(f'| {ds} | ' + ' | '.join(f'{v:.1f}' if v is not None else '–' for v in vals) + ' |')
md.append('| **平均** | ' + ' | '.join(f'**{sum(v) / len(v):.1f}**' if None not in v else '–' for v in ea.values()) + ' |')

# other image groups (development runs)
md += ['', '## 3. 圖片：其他所有實驗群組（開發過程）', '',
       '同一群組的所有 fold 平均。設定的完整欄位見 `image_runs.csv`。`data_root = data` 的是早期用 HF 有損壓縮 COCO 的結果（見 dataset.md 的警告），**不能和主表比較**。', '',
       '| 群組 | 筆數 | 平均 mIoU | data_root | CRF | 題數上限 | 主要設定 | 說明 |', '|---|---|---|---|---|---|---|---|']
NOTE = {'ref-orig': '官方程式重跑（主表）', 'ref-ss': '只用 SS（主表）', 'ref-ssgate': 'SS + 閘門（主表）', 'ref-tsel': '+ 選 τ（主表）',
        'ref-iprop': '最終方法（主表）', 'ref-ssa': 'SS 變體：--ss-area0 0.05（未採用；result.json 未記錄此參數）',
        'ext-orig': '新資料集：原版', 'ext-ss': '新資料集：SS', 'ext-gate': '新資料集：SS + 閘門',
        'base': '早期：原版（HF 有損 COCO）', 'ss': '早期：SS', 'ssg': '早期：SS 變體', 'pooled': '早期：池化分群（加速）',
        'pooledss': '早期：池化分群 + SS', 'scipy': 'scipy 分群（與 sklearn 相同、較快）', 'vitb-base': 'ViT-B 骨幹', 'vitb-ss': 'ViT-B + SS',
        'seed1-base': '換隨機種子（seed 1）', 'seed1-ss': '換隨機種子（seed 1）+ SS', 'seed2-base': 'seed 2', 'seed2-ss': 'seed 2 + SS',
        'basecrf': '早期：原版 + CRF', 'sscrf': '早期：SS + CRF'}
for g in sorted(by):
    rs = [r for r in rows if r['group'] == g]
    r0 = rs[0]
    cfg = ', '.join(f'{k}={r0[k]}' for k in ['self_support', 'ss_max_ref_drop', 'tau_select', 'intra_prop_w', 'cluster_method', 'model_size', 'seed']
                    if r0.get(k) not in (None, '', 0, 0.0, False, 'null'))
    md.append(f"| {g} | {len(rs)} | {sum(r['miou'] for r in rs) / len(rs):.2f} | {r0['data_root']} | {r0['crf_mask_refinement']} | "
              f"{r0['max_episodes'] or '全部'} | {cfg} | {NOTE.get(g, '訓練題調參（trn）' if g.startswith('tune') else '')} |")

# ---------------- FSVOS ----------------
fr = []
for s in sorted(glob.glob('output/fsvos/*/summary.json')):
    name = s.split('/')[-2]
    m = re.match(r'(val|test)(\d)_(.+)', name)
    if not m:
        continue
    d = json.load(open(s)); a = d.get('args', {})
    fr.append({'run': name, 'split': m.group(1), 'fold': int(m.group(2)), 'variant': m.group(3),
               'J': round(d['J'], 2), 'F': round(d['F'], 2),
               'per_class_J': json.dumps({k: round(v[0], 1) for k, v in d['per_class'].items()}, ensure_ascii=False),
               'per_class_F': json.dumps({k: round(v[1], 1) for k, v in d['per_class'].items()}, ensure_ascii=False),
               'cfg': a.get('cfg', ''), 'vss_from': a.get('vss_from', ''), 'vss_k': a.get('vss_k', ''),
               'source': s})
with open(f'{OUT}/fsvos_runs.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(fr[0])); w.writeheader(); w.writerows(fr)
VAR = {'orig': '原版 INSID3（逐幀）', 'ss': '+ SS', 'ssgate': '+ SS + 閘門', 'tsel': '逐幀（SS + 閘門 + 選 τ）＝第一遍',
       'tsel2': '第一遍（重跑，確認可重現）', 'vss1': 'VSS K=1', 'vss3': 'VSS K=3', 'vss3rand': 'VSS 隨機 3 幀（消融）',
       'vss5': 'VSS K=5（第 6 輪）', 'vss8': 'VSS K=8', 'vss5it2': 'VSS 疊代 2 次（第 7 輪）', 'vss5only': 'VSS 只用影片內參考（第 8 輪）',
       'vss5vtau': 'VSS 整部影片同一 τ（第 11 輪）', 'vss5max': 'VSS 分開原型取最大（第 14 輪）',
       'tsel_vipmtsup': '第一遍，完全照 VIPMT 抽支援幀'}
for split in ['test', 'val']:
    sub = [r for r in fr if r['split'] == split]
    folds = sorted({r['fold'] for r in sub})
    md += ['', f'## {4 if split == "test" else 5}. MiniVSPW {split}（J / F，每 fold）', '',
           '每格是「J（J&F）」。第 1～18 輪的 val 結論是用 J&F 比較的。這裡由存檔的 J、F 重新計算，和 problem_and_solution.md 裡抄錄的值可能差 ±0.1（四捨五入）。', '',
           '| 版本 | ' + ' | '.join(f'fold {f}' for f in folds) + ' | 平均 J | 平均 F | 平均 J&F |', '|---|' + '---|' * (len(folds) + 3)]
    for v in VAR:
        rs = {r['fold']: r for r in sub if r['variant'] == v}
        if not rs:
            continue
        J = [rs[f]['J'] for f in folds if f in rs]; Fm = [rs[f]['F'] for f in folds if f in rs]
        part = '' if len(J) == len(folds) else '（只跑部分 fold）'
        md.append(f'| {VAR[v]}{part} | ' + ' | '.join(f"{rs[f]['J']:.1f}（{(rs[f]['J'] + rs[f]['F']) / 2:.1f}）" if f in rs else '–' for f in folds) +
                  f' | {sum(J) / len(J):.1f} | {sum(Fm) / len(Fm):.1f} | {(sum(J) + sum(Fm)) / (2 * len(J)):.1f} |')

pp = 'results/fsvos_propagation.json'
if os.path.exists(pp):
    P = json.load(open(pp))
    with open(f'{OUT}/fsvos_propagation.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['split', 'fold', 'variant', 'J', 'F', 'JF', 'note']); w.writeheader()
        for r in P['rows']:
            w.writerow({k: r.get(k, '') for k in w.fieldnames})
    md += ['', '## 6. MiniVSPW：可信幀標籤傳播（第 15、17、18 輪）', '', P['note'], '',
           '| split | fold | 版本 | J | F | J&F | 備註 |', '|---|---|---|---|---|---|---|']
    for r in P['rows']:
        md.append(f"| {r['split']} | {r['fold']} | {r['variant']} | {r.get('J', '–')} | {r.get('F', '–')} | {r.get('JF', '–')} | {r.get('note', '')} |")

pv = 'output/fsvos/pervideo_test.json'
if os.path.exists(pv):
    V = json.load(open(pv))
    keys = sorted(V, key=lambda k: V[k]['J_final'] - V[k]['J_per_frame'])
    with open(f'{OUT}/fsvos_pervideo_test.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['video', 'fold', 'class', 'frames', 'gt_frames', 'gt_area', 'trusted_stab',
                                          'J_orig', 'J_per_frame', 'J_final', 'gain', 'gain_vs_orig'])
        w.writeheader()
        for k in keys:
            v = V[k]
            w.writerow({'video': k.split(':')[1], 'fold': k.split(':')[0], **{x: v.get(x, '') for x in ['class', 'frames', 'gt_frames', 'gt_area', 'trusted_stab', 'J_orig', 'J_per_frame', 'J_final']},
                        'gain': round(v['J_final'] - v['J_per_frame'], 1),
                        'gain_vs_orig': round(v['J_final'] - v['J_orig'], 1) if 'J_orig' in v else ''})
    up = sum(V[k]['J_final'] > V[k]['J_per_frame'] + 1 for k in V); dn = sum(V[k]['J_final'] < V[k]['J_per_frame'] - 1 for k in V)
    md += ['', '## 7. MiniVSPW test：每支影片', '',
           f'共 {len(V)} 段（類別, 影片）。最終方法比改良逐幀好（> +1 J）{up} 段、差（< −1 J）{dn} 段，其餘持平。'
           + (f"和原始 INSID3 比：好 > 5 J {sum(V[k]['J_final'] > V[k]['J_orig'] + 5 for k in V)} 段、差 > 5 J {sum(V[k]['J_final'] < V[k]['J_orig'] - 5 for k in V)} 段。"
              if all('J_orig' in v for v in V.values()) else '') +
           '每支影片的 J = 該影片所有幀 IoU 的平均（和官方「先對類別所有幀平均」的算法不同，只用來比較個別影片）。完整清單見 `fsvos_pervideo_test.csv`。']

# ---------------- YouTube-VIS 2021 (self-built FSVOS folds) ----------------
yr = []
for s_ in sorted(glob.glob('output/fsvos_ytvis21/*/summary.json')):
    name = s_.split('/')[-2]; m = re.match(r'test(\d)_(.+)', name)
    if not m:
        continue
    d = json.load(open(s_))
    yr.append({'run': name, 'fold': int(m.group(1)), 'variant': m.group(2), 'J': round(d['J'], 2), 'F': round(d['F'], 2),
               'per_class_J': json.dumps({k: round(v[0], 1) for k, v in d['per_class'].items()}, ensure_ascii=False),
               'source': s_})
for lg in sorted(glob.glob('output/fsvos_ytvis21/test*_prop.log')):
    t = open(lg).read(); m = re.search(r'test(\d).*w=1\.0:\s+J ([\d.]+)\s+F ([\d.]+)', t)
    if m:
        yr.append({'run': os.path.basename(lg)[:-4], 'fold': int(m.group(1)), 'variant': 'prop', 'J': float(m.group(2)),
                   'F': float(m.group(3)), 'per_class_J': '', 'source': lg})
if yr:
    with open(f'{OUT}/fsvos_ytvis21_runs.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(yr[0])); w.writeheader(); w.writerows(yr)
    YV = {'orig': '原始 INSID3（逐幀）', 'tsel': '我們：改良逐幀', 'prop': '我們：最終（可信幀傳播）'}
    folds = sorted({r['fold'] for r in yr})
    md += ['', '## 7b. YouTube-VIS 2021（自建 FSVOS fold，J / F）', '',
           '自建基準（dataset.md §2.8）：數字**不能**和用 2019 版的論文比較，只比較方法之間。每格是「J（F）」。', '',
           '| 方法 | ' + ' | '.join(f'fold {f}' for f in folds) + ' | 平均 J | 平均 F |', '|---|' + '---|' * (len(folds) + 2)]
    for v, nm in YV.items():
        rs = {r['fold']: r for r in yr if r['variant'] == v}
        if not rs:
            continue
        J = [rs[f]['J'] for f in folds if f in rs]; Fm = [rs[f]['F'] for f in folds if f in rs]
        part = '' if len(J) == len(folds) else '（只跑部分 fold）'
        md.append(f'| {nm}{part} | ' + ' | '.join(f"{rs[f]['J']:.1f}（{rs[f]['F']:.1f}）" if f in rs else '–' for f in folds) +
                  f' | {sum(J) / len(J):.1f} | {sum(Fm) / len(Fm):.1f} |')

# ---------------- DAVIS ----------------
dr = []
for s in sorted(glob.glob('output/davis_*.json') + glob.glob('output/vos/*.json')):
    d = json.load(open(s))
    if 'J_mean' in d:
        dr.append({'run': os.path.basename(s)[:-5], 'setting': json.dumps(d.get('args', {}).get('method', d.get('variant', ''))),
                   'J': round(100 * d['J_mean'] if d['J_mean'] <= 1 else d['J_mean'], 2), 'F': '', 'JF': '',
                   'note': '舊版逐物體 J（允許重疊，非官方算法）', 'source': s})
for s in sorted(glob.glob('output/vos/v2/*.json')):
    d = json.load(open(s))
    for k, v in d.get('summary', {}).items():
        dr.append({'run': os.path.basename(s)[:-5], 'setting': k, 'J': round(v['J'], 2), 'F': round(v['F'], 2),
                   'JF': round(v['JF'], 2), 'note': f"官方 J&F；split={d['args'].get('split')}，影片數={d['args'].get('videos', '全部')}",
                   'source': s})
with open(f'{OUT}/davis_runs.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(dr[0])); w.writeheader(); w.writerows(dr)
md += ['', '## 8. DAVIS 2017', '', f'共 {len(dr)} 筆，見 `davis_runs.csv`。重點（val，30 支影片，官方 J&F）：原版 61.6 → '
       'SS + 閘門 + 位置先驗 62.7 → 互斥分配 + 傳播融合 71.5；DINOv3 標準傳播（短邊 960）75.2 最好。分析見問題 1、2。']

md += ['', '## 9. 原始檔案位置（不在 GitHub 上）', '',
       '| 內容 | 位置 |', '|---|---|',
       '| 圖片每次實驗的 log 與 result.json | `output/exp/<run>_<日期>/`、`output/exp/<run>.log` |',
       '| 官方原版程式重跑的 log | `../insid3_official/output/exp/ref-orig-*.log` |',
       '| 創新循環的診斷資料（每題的 IoU、τ、穩定度…） | `output/creative/*.json`、`*.log` |',
       '| MiniVSPW 每幀預測 mask（壓縮） | `output/fsvos/<split><fold>_<版本>/masks/*.npz` |',
       '| MiniVSPW 每支影片分數 | `output/fsvos/pervideo_test.json` |',
       '| DAVIS 預測與標籤圖 | `output/vos/` |']
open(f'{OUT}/README.md', 'w').write('\n'.join(md) + '\n')
print(f'{len(rows)} image rows, {len(fr)} fsvos runs, {len(dr)} davis rows -> {OUT}/')
