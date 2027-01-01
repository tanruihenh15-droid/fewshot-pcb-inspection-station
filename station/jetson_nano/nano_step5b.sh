#!/bin/sh
# Step 5b: the pipeline again, with all GPU work in one thread (YOLO for the next photo between two
# DINOv3 runs). Run on the Nano from ~/nano_eval, after `sudo jetson_clocks`. About 15 minutes.
cd ~/nano_eval || exit 1
export OPENBLAS_CORETYPE=ARMV8
tegrastats --interval 2000 --logfile ~/nano_eval/tegra_step5b.log &
sleep 1
env PYTHONPATH=$HOME/nano_eval/sift_env python3 nano_pipeline.py --mode pipeline3 \
    --dump nano_frames --raw nano_raw --config dino.json --template template.png --yolo board_yolo_fp16.engine \
    --dino /home/pi/dino_b0_5w.engine /home/pi/dino_b1_11_5w.engine --norms dinov3_norms.npz \
    --scorer-engine gpu_score_768.engine --mask-scale 0.25 --ref score_dino_ms025 --out pipe_par3 \
    2>&1 | grep -v "^[0-9]*/[0-9]*$" | tail -7
tegrastats --stop
echo "== max temperatures"
grep -o "[A-Za-z]*@[0-9.]*C" ~/nano_eval/tegra_step5b.log | awk -F@ '{gsub("C","",$2); if ($2+0 > m[$1]) m[$1] = $2+0} END {for (k in m) print k, m[k]}'
echo "== step 5b done"
