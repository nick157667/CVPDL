#!/usr/bin/env bash
# Download the extra (not-in-paper) datasets into data/_src/<name>/. Resumable-ish: skips finished files.
cd "$(dirname "$0")/../data/_src"
G=~/miniconda3/envs/insid3/bin/gdown
get_gd() { [ -s "$1/$2" ] || $G -q --fuzzy "https://drive.google.com/file/d/$3/view" -O "$1/$2"; echo "$1/$2: $(stat -c %s "$1/$2" 2>/dev/null) bytes"; }
get_gd fss1000   FSS-1000.zip            1Fn-cUESMMF1pQy8Xff-vPQvXJdZoUlP3 &
get_gd deepglobe deepglobe_preproc.zip   12Dljy04maKIim3mZsR50CEOC3_ROZLCg &
get_gd voc2012   SegmentationClassAug.zip 10zxG2VExoEZUeyQl_uXga2OWHjGeZaf2 &
get_gd perseg    PerSeg.zip              18TbrwhZtAPY5dlaoEqkPa5h08G9Rjcio &
( [ -s voc2012/VOCtrainval_11-May-2012.tar ] || curl -sL --retry 3 -o voc2012/VOCtrainval_11-May-2012.tar https://huggingface.co/datasets/csdhbg/PASCAL_VOC_backup_from_JimmyUnleashed/resolve/main/VOCtrainval_11-May-2012.tar; echo "voc2012 md5 $(md5sum voc2012/VOCtrainval_11-May-2012.tar | cut -c1-32) (official 6cd6e144f989b92b3379bac3b3de84fd)" ) &
( [ -s davis/DAVIS-2017-trainval-480p.zip ] || curl -sL --retry 3 -o davis/DAVIS-2017-trainval-480p.zip https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip; echo "davis: $(stat -c %s davis/DAVIS-2017-trainval-480p.zip) bytes" ) &
( [ -s kvasir/kvasir-seg.zip ] || curl -sL --retry 3 -o kvasir/kvasir-seg.zip https://datasets.simula.no/downloads/kvasir-seg.zip; echo "kvasir: $(stat -c %s kvasir/kvasir-seg.zip) bytes" ) &
wait; echo ALL_DONE
