#!/bin/bash
# A persistent CPU-only torch venv in the home folder (/tmp is wiped when WSL restarts).
# Kept separate from ~/hailo_dfc so the Dataflow Compiler's pinned packages are never touched.
set -e
V="$HOME/torchcpu"
[ -x "$V/bin/python" ] || python3 -m venv "$V"
"$V/bin/pip" install -q --upgrade pip
"$V/bin/pip" install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
"$V/bin/pip" install -q numpy opencv-python-headless onnx onnxruntime onnxscript
"$V/bin/python" -c "import torch, torchvision, onnx, onnxruntime, cv2; print('ok', torch.__version__, torchvision.__version__)"
