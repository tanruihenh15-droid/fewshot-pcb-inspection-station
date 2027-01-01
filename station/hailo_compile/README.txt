Hailo toolchain scripts - backup of WSL ~/hailo_work (scripts only)
=================================================================

Copied 2026-10-09 from Ubuntu-22.04 (WSL) ~/hailo_work. These run on the LAPTOP inside WSL with the
Hailo Dataflow Compiler 3.33.1 venv (~/hailo_dfc), never on the Pi. The large intermediate files
(.onnx, .har, .npy caches, calibration images, about 9 GB) were NOT copied; they can be rebuilt
from these scripts. The compiled .hef files are on the Pi.

To restore after a WSL reinstall: copy this folder back to ~/hailo_work and run the scripts from there.

Deployed path - WideResNet-50-2 layer3 backbone on the Hailo-8 (thesis 4.7)
  wrn_export.py          PyTorch WRN-50-2 up to layer3 -> ONNX 768x768, BN folded (venv ~/torchcpu)
  wrn_post.py            host 3x3 average + L2, checked against the Kaggle notebook
  cnn_quant_eval.py      quantised-emulator fidelity and verdicts on the held-out sets
  compile_wrn.py         compile to wrn50_l3.hef (multi-context)
  setup_torchcpu.sh      persistent CPU PyTorch venv (~/torchcpu)

Board detector (YOLO) on the Hailo-8
  build_yolo_hef.py      one-class perfboard YOLOv8n -> board_yolo.hef (head cut at /model.22 convs)
  router_yolo/setup.sh, router_yolo/build_board2_hef.py
                         two-class YOLOv8n (custom_board, d1_r32) -> board2_yolo.hef

Closed path - DINOv3 on the Hailo-8 (thesis 4.7.2, final cosine 0.46)
  softmax_probe.py, inspect_block.py, inspect_ends.py, logit_range.py, block0_check.py
  dinov3_hailo_export.py, parse_dinov3_hailo.py, optimize_dinov3_hailo.py, split_build.py,
  make_x0_calib.py, plumbing_check.py, noise_check.py, read_noise.py, conv16_line.py,
  final_fidelity.py, run_full_q.sh, quant_eval.py, try_precision.sh, try_matmul_corr.sh, ...

GPU fp16 check (Jetson question)
  make_split_fp16.py     block 0 fp32 + blocks 1-11 fp16 split used on the Kaggle T4

notebook_builders/       scripts that generate the Kaggle notebooks (CNN backbone check, fp16 check)
