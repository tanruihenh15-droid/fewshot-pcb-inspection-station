#!/bin/sh
# Step 0 + 1 of the "push the Nano" test. Run on the Nano from ~/nano_eval, AFTER `sudo jetson_clocks`.
#   a) front stages at mask scale 1.0 with the clocks locked (step 0: what jetson_clocks alone buys)
#   b) for mask scale 0.5 and 0.25: front -> Nano canonical frames -> SIFT registration (refs and tests)
#      -> DINOv3 features -> scoring. The references are re-framed at the same mask scale, so the bank
#      and the test frames go through the same path (the reason 0.5 failed on the Pi in October).
# tegrastats logs temperature and clocks every 2 s for the whole run (heatsink only, no fan).
cd ~/nano_eval || exit 1
export OPENBLAS_CORETYPE=ARMV8
SIFT="env PYTHONPATH=$HOME/nano_eval/sift_env"
tegrastats --interval 2000 --logfile ~/nano_eval/tegra_step1.log &
sleep 1
echo "== power mode"; nvpmodel -q
echo "== a) mask 1.0, clocks locked"
$SIFT python3 nano_front_stages.py --dump nano_frames --raw nano_raw --config wrn.json \
    --engine board_yolo_fp16.engine --out front_ms100_clk 2>&1 | tail -7
for ms in 0.5 0.25; do
  s=$(echo $ms | tr -d .)          # 05, 025
  echo "== b) mask $ms"
  $SIFT python3 nano_front_stages.py --dump nano_frames --raw nano_raw --config wrn.json \
      --engine board_yolo_fp16.engine --mask-scale $ms --out front_ms$s --save-canon canon_ms$s 2>&1 | tail -7
  $SIFT python3 nano_cpu_stages.py --dump nano_frames --canon canon_ms$s --config wrn.json --template template.png \
      --features feat_wrn_nano --out cpu_reg_ms$s --matcher bf --save-warped frames_ms$s 2>&1 | grep -E "registration|Error|error"
  python3 nano_features.py --backbone dinov3 --engine /home/pi/dino_b0_5w.engine /home/pi/dino_b1_11_5w.engine \
      --norms dinov3_norms.npz --frames frames_ms$s --out feat_dino_ms$s 2>&1 | tail -2
  python3 nano_cpu_stages.py --dump frames_ms$s --config dino.json --features feat_dino_ms$s --out score_dino_ms$s \
      --skip-register --scorer gemm 2>&1 | grep -E "verdicts|Error|error"
done
tegrastats --stop
echo "== max temperatures"
grep -o "[A-Za-z]*@[0-9.]*C" ~/nano_eval/tegra_step1.log | awk -F@ '{gsub("C","",$2); if ($2+0 > m[$1]) m[$1] = $2+0} END {for (k in m) print k, m[k]}'
echo "== step 1 done"
