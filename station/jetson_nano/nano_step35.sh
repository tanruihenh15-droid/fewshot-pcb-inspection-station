#!/bin/sh
# Steps 3 and 5 of the "push the Nano" test. Run on the Nano from ~/nano_eval, after `sudo jetson_clocks`.
#   3a) build the GPU scorer engine (fp32) from gpu_score_768.onnx
#   3b) GPU scoring of the step 1 features (feat_dino_ms025), checked board by board against the CPU scoring
#   5a) the whole chain photo -> verdict, one board at a time (latency)
#   5b) the same as a two-stage pipeline, CPU thread + GPU thread (throughput)
cd ~/nano_eval || exit 1
export OPENBLAS_CORETYPE=ARMV8
SIFT="env PYTHONPATH=$HOME/nano_eval/sift_env"
tegrastats --interval 2000 --logfile ~/nano_eval/tegra_step35.log &
sleep 1
echo "== 3a) build gpu_score_768.engine"
/usr/src/tensorrt/bin/trtexec --onnx=gpu_score_768.onnx --saveEngine=gpu_score_768.engine --workspace=1024 \
    2>&1 | grep -E "GPU Compute Time|median|Engine built|Error|error|FAILED" | head -8
echo "== 3b) GPU scoring vs CPU scoring, same features"
$SIFT python3 gpu_scorer.py --backend trt --engine gpu_score_768.engine --dump frames_ms025 --config dino.json \
    --features feat_dino_ms025 --out score_dino_gpu --compare 2>&1 | tail -5
ARGS="--dump nano_frames --raw nano_raw --config dino.json --template template.png --yolo board_yolo_fp16.engine \
 --dino /home/pi/dino_b0_5w.engine /home/pi/dino_b1_11_5w.engine --norms dinov3_norms.npz \
 --scorer-engine gpu_score_768.engine --mask-scale 0.25 --ref score_dino_ms025"
echo "== 5a) sequential"
$SIFT python3 nano_pipeline.py --mode sequential $ARGS --out pipe_seq 2>&1 | grep -v "^[0-9]*/[0-9]*$" | tail -7
echo "== 5b) pipeline"
$SIFT python3 nano_pipeline.py --mode pipeline $ARGS --out pipe_par 2>&1 | grep -v "^[0-9]*/[0-9]*$" | tail -7
tegrastats --stop
echo "== max temperatures"
grep -o "[A-Za-z]*@[0-9.]*C" ~/nano_eval/tegra_step35.log | awk -F@ '{gsub("C","",$2); if ($2+0 > m[$1]) m[$1] = $2+0} END {for (k in m) print k, m[k]}'
echo "== steps 3 and 5 done"
