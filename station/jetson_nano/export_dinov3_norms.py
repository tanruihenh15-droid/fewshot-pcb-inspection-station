"""Save the two final DINOv3 LayerNorms for nano_features.py, from the deployed graph.

The Nano engines stop at the raw taps 9 and 11; the deployed dinov3_768_sim.onnx applies these
two norms after them. Run on the laptop from the FYP Project folder:
    python jetson_nano/export_dinov3_norms.py
The source graph is only read.
"""
import os

import numpy as np
import onnx
from onnx import numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "kaggle_fp16_check", "dinov3_768_sim.onnx")
DST = os.path.join(HERE, "dinov3_norms.npz")

m = onnx.load(SRC)
init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
out = {}
for tap, name in (("9", "/norm/LayerNormalization"), ("11", "/norm_1/LayerNormalization")):
    n = next(x for x in m.graph.node if x.name == name)
    eps = next((onnx.helper.get_attribute_value(a) for a in n.attribute if a.name == "epsilon"), 1e-5)
    out["w" + tap] = init[n.input[1]].astype(np.float32)
    out["b" + tap] = init[n.input[2]].astype(np.float32)
    out["eps" + tap] = np.float32(eps)
np.savez(DST, **out)
print("saved", DST, {k: v.shape for k, v in out.items()})
