#!/bin/bash
# [Ours] final masks + strips / GIFs for the report (4 example videos)
cd "$(dirname "$0")/.."
PY=${PY:-python}
F=output/fsvos; V=output/vid_cs/viz; Y=output/fsvos_ytvis21; YR=data_ref/YTVIS21_480p/data; MR=data_ref/VSPW_480p/data
P="$PY tools/fsvos_propfuse.py --w 1 --score stab_back"
# exp 1: val1 41/1163_ayuSarPEafI
$P --split val --fold 1 --pass1 $F/{split}{fold}_tsel --pass2 $F/{split}{fold}_tsel --only 41/1163_ayuSarPEafI --save-masks $V/val1_base
$P --split val --fold 1 --pass1 $F/{split}{fold}_cs --pass2 $F/{split}{fold}_cs --only 41/1163_ayuSarPEafI --save-masks $V/val1_csfull
# agree: test2 90/869 (win), test1 51/1372 (loss)
for spec in "2 90/869_iQcp5DqFgVw" "1 51/1372_4n-UrApAvho"; do set -- $spec
  $P --split test --fold $1 --pass1 $F/{split}{fold}_tsel --pass2 $F/{split}{fold}_tsel --only $2 --save-masks $V/test$1_base
  $P --split test --fold $1 --pass1 $F/{split}{fold}_tsel --pass2 $F/{split}{fold}_tsel --agree-from $F/{split}{fold}_cs --only $2 --save-masks $V/test$1_agree
done
# YouTube-VIS: test0 1/507ce3c1b8
$PY tools/fsvos_propfuse.py --w 1 --score stab --root $YR --split test --fold 0 --pass1 $Y/{split}{fold}_tsel --pass2 $Y/{split}{fold}_tsel --only 1/507ce3c1b8 --save-masks $V/yt0_stab
$P --root $YR --split test --fold 0 --pass1 $Y/{split}{fold}_tsel --pass2 $Y/{split}{fold}_tsel --only 1/507ce3c1b8 --save-masks $V/yt0_back
R="$PY tools/vid_render.py"
$R --root $MR --key 41/1163_ayuSarPEafI --out $V/out/exp1 --title "實驗 1：逐幀變準了，最終結果卻一模一樣（MiniVSPW val）" \
   --row "正確答案:gt" --row "逐幀：原本的切法:pass1:$F/val1_tsel:orange" --row "逐幀：cycle-semantic:pass1:$F/val1_cs:purple" \
   --row "最終：原本的切法\n＋傳播:final:$V/val1_base:orange" --row "最終：cycle-semantic\n＋傳播:final:$V/val1_csfull:purple"
$R --root $MR --key 90/869_iQcp5DqFgVw --out $V/out/agree_win --title "agree 進步的例子：桌子（MiniVSPW test）" \
   --row "正確答案:gt" --row "stab×back 的挑法:final:$V/test2_base:orange" --row "agree 的挑法:final:$V/test2_agree:green"
$R --root $MR --key 51/1372_4n-UrApAvho --out $V/out/agree_loss --title "agree 退步的例子：卡車（MiniVSPW test）" \
   --row "正確答案:gt" --row "stab×back 的挑法:final:$V/test1_base:orange" --row "agree 的挑法:final:$V/test1_agree:green"
$R --root $YR --key 1/507ce3c1b8 --out $V/out/ytvis_win --title "YouTube-VIS：加了反向比對後挑對可信幀（飛機）" \
   --row "正確答案:gt" --row "只用穩定度:final:$V/yt0_stab:orange" --row "穩定度 × 反向比對:final:$V/yt0_back:green"
ls -la $V/out
