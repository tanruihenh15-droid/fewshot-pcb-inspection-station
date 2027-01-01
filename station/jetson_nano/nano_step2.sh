#!/bin/sh
# Step 2 of the "push the Nano" test: SIFT on a downscaled frame. Run on the Nano from ~/nano_eval,
# after `sudo jetson_clocks`. Input = the step 1 winner (mask scale 0.25 canonical frames, canon_ms025).
# --dump frames_ms025 makes pv_same / warp diff compare against step 1's own registration (full-size SIFT).
# A cap on the number of keypoints was dropped before this run: on the laptop it saved no time (the scale
# space, not the keypoint count, costs the time) and cut inliers from 244 to 60.
cd ~/nano_eval || exit 1
export OPENBLAS_CORETYPE=ARMV8
SIFT="env PYTHONPATH=$HOME/nano_eval/sift_env"
tegrastats --interval 2000 --logfile ~/nano_eval/tegra_step2.log &
sleep 1
for sc in 0.75 0.5; do
  s=$(echo $sc | tr -d .)          # 075, 05
  echo "== SIFT scale $sc"
  $SIFT python3 nano_cpu_stages.py --dump frames_ms025 --canon canon_ms025 --config wrn.json --template template.png \
      --features feat_wrn_nano --out cpu_reg_s$s --matcher bf --sift-scale $sc --save-warped frames_s$s \
      2>&1 | grep -E "SIFT from|median ms|registration|Error|error"
  python3 nano_features.py --backbone dinov3 --engine /home/pi/dino_b0_5w.engine /home/pi/dino_b1_11_5w.engine \
      --norms dinov3_norms.npz --frames frames_s$s --out feat_dino_s$s 2>&1 | tail -2
  python3 nano_cpu_stages.py --dump frames_s$s --config dino.json --features feat_dino_s$s --out score_dino_s$s \
      --skip-register --scorer gemm 2>&1 | grep -E "verdicts|Error|error"
done
tegrastats --stop
echo "== max temperatures"
grep -o "[A-Za-z]*@[0-9.]*C" ~/nano_eval/tegra_step2.log | awk -F@ '{gsub("C","",$2); if ($2+0 > m[$1]) m[$1] = $2+0} END {for (k in m) print k, m[k]}'
echo "== step 2 done"
