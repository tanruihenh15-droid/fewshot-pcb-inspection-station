#!/usr/bin/env bash
# Round 4 (camera back at the round-2 height, recalibrated, 2026-11-29): build 5-shot banks on the device
# and score every r4 set, for the ORIGINAL method and for the two-stage method side by side.
#   wrn768  = WRN-50 layer3 (Hailo), 768, R1-R3, top-5, A3        (original)
#   dino768 = DINOv3 768, R1-R3, top-5, A3                          (original)
#   wrnt2p  = WRN-50 2x2 tiles, R2, A3 + component presence stage   (two-stage)
# Banks: ref5a = r4_ref 0000-0004 (A-E), ref5b = 0005-0009. Unseen boards: leave-one-board-out inside
# each bank, tested on that board's two r4_ref photos and its r4_norm photos (r4_norm is A-E repeated).
# Every scored set also saves its distance maps (--maps-out) so each defect is checked at its own place.
#   dino768p = DINOv3 768 + component presence stage (two-stage with DINOv3)
#   dino768s / dino768ps = DINOv3 768 with smooth_sigma 1 (map smoothing), without / with the presence stage
# Run from ~/yolo_project/esp32 with the venv active:   bash ../Raspi/esp32_r4_eval.sh
# Only some configurations:   CFGS="dino768p" bash ../Raspi/esp32_r4_eval.sh
# Resumable: built exports and non-empty CSVs are skipped.
set -u
B=../Raspi
D=dataset
OUT=r4_out
mkdir -p $OUT r2_banks
declare -A BASE=([wrn768]=pi_export_wrn_base_box [dino768]=pi_export_dino_base_box [wrnt2p]=r3_base_wrnt2 [dino768p]=pi_export_dino_base_box [dino768s]=r4_base_dino_s [dino768ps]=r4_base_dino_s)
declare -A PRES=([wrn768]="" [dino768]="" [wrnt2p]="--presence" [dino768p]="--presence" [dino768s]="" [dino768ps]="--presence")
# DINOv3 768 with the distance map smoothed (sigma 1 patch, fixed on round 2 BEFORE round 4 was scored)
if [ ! -f r4_base_dino_s/pi_config.json ]; then
  rm -rf r4_base_dino_s && cp -r pi_export_dino_base_box r4_base_dino_s
  python - r4_base_dino_s/pi_config.json <<'PY'
import json, sys
p = sys.argv[1]; c = json.load(open(p)); c["scoring"]["smooth_sigma"] = 1.0
for k in ("supports", "references"):
    c.pop(k, None)
json.dump(c, open(p, "w"), indent=2)
PY
fi
[ -f r3_base_wrnt2/pi_config.json ] || { echo "r3_base_wrnt2 missing: run esp32_r3_eval.sh once (it makes the base)"; exit 1; }

refs=($(ls $D/r4_ref/*.jpg | sort))
norm=($(ls $D/r4_norm/*.jpg | sort))
[ ${#refs[@]} -eq 10 ] || { echo "r4_ref must hold 10 photos, has ${#refs[@]}"; exit 1; }
SETS=$(ls -d $D/r4_* | grep -v -E "r4_ref$|r4_check$")
echo "test sets:" $SETS
BOARDS=(A B C D E)
for r in a b; do
  off=0; [ $r = b ] && off=5
  rm -rf r2_banks/r4$r && mkdir -p r2_banks/r4$r
  for j in 0 1 2 3 4; do cp ${refs[$((j+off))]} r2_banks/r4$r/; done
  for i in 0 1 2 3 4; do
    bd=r2_banks/r4${r}_${BOARDS[$i]}; rm -rf $bd && mkdir -p $bd
    for j in 0 1 2 3 4; do [ $j -ne $i ] && cp ${refs[$((j+off))]} $bd/; done
  done
done
for i in 0 1 2 3 4; do      # board X = r4_ref i and i+5, r4_norm i, i+5, i+10, ...
  t=r4_test_${BOARDS[$i]}; rm -rf $t && mkdir -p $t && cp ${refs[$i]} ${refs[$((i+5))]} $t/
  for ((k=i; k<${#norm[@]}; k+=5)); do cp ${norm[$k]} $t/; done
done

done_csv() { [ "$( [ -f $1 ] && wc -l < $1 || echo 0)" -gt 1 ]; }
build() {   # cfg, refs dir, n, out
  if grep -q rebuilt_with $4/pi_config.json 2>/dev/null; then echo "##### $4 - already built, skipped"; return; fi
  rm -rf $4; echo "##### build $4"
  python $B/rebuild_bank.py --export ${BASE[$1]} --refs $2 --relist --n-refs $3 --new-template ${PRES[$1]} \
      --out $4 --threads 4 2>&1 | grep -E "NEW TEMPLATE|threshold|presence|failed|rror"
}
score() {   # export, dir, tag, heat(0/1)
  done_csv $OUT/$3.csv && { echo "=== $3 - done, skipped"; return; }
  echo "=== $3"
  h=""; [ $4 = 1 ] && h="--heatmap-dir $OUT/heat_$3 --heatmap-all"
  python $B/inference_onnx.py --export $1 --dir $2 --threads 4 --csv $OUT/$3.csv --maps-out $OUT/maps_$3.npz $h \
      2>&1 | grep -v "^\[" | tail -3
}
for c in ${CFGS:-wrnt2p wrn768 dino768}; do
  for r in a b; do
    ex=r4_exp_${c}_ref5$r
    build $c r2_banks/r4$r 5 $ex
    cp $ex/pi_config.json $OUT/config_${c}_ref5$r.json; cp $ex/template.png $OUT/template_${c}_ref5$r.png
    for s in $SETS; do score $ex $s ${c}_ref5${r}_$(basename $s) 1; done
    for X in A B C D E; do
      lx=r4_exp_${c}_ref5${r}_lobo_$X
      build $c r2_banks/r4${r}_$X 4 $lx
      score $lx r4_test_$X ${c}_ref5${r}_lobo_$X 0
    done
  done
done 2>&1 | tee -a $OUT/log.txt
echo "done: everything is in $OUT/"
