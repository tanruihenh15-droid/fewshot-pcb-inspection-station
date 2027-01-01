"""Down-convert effb4_s16.onnx (opset 17, IR 8) to opset 13 / IR 7 for TensorRT 8.2 (JetPack 4.6, Jetson Nano P3450).

Run on the laptop from the FYP Project folder:  python jetson_nano/convert_effb4_op13.py
The original hailo_toolchain/pi_bench/effb4_s16.onnx is only read, never modified.
"""
import os
import numpy as np
import onnx
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "hailo_toolchain", "pi_bench", "effb4_s16.onnx")
DST = os.path.join(HERE, "effb4_s16_op13.onnx")

# Same relabelling as convert_wrn_op13.py: onnx.version_converter has no down-adapters, and
# Conv/Sigmoid/Mul/GlobalAveragePool/Add have identical semantics in opset 13 and 17 (v14
# Mul/Add only added dtypes), so relabelling is exact; checker + output comparison confirm it.
m13 = onnx.load(SRC)
ops = {n.op_type for n in m13.graph.node}
assert ops <= {"Conv", "Sigmoid", "Mul", "GlobalAveragePool", "Add"}, ops
m13.opset_import[0].version = 13
m13.ir_version = 7  # TRT 8.2's bundled ONNX parser predates IR 8
onnx.checker.check_model(m13)
onnx.save(m13, DST)
print("saved", DST, "opset", m13.opset_import[0].version, "IR", m13.ir_version)

# Same input through both models on CPU: outputs must match
rng = np.random.default_rng(0)
x = rng.standard_normal((1, 3, 768, 768)).astype(np.float32)
a = ort.InferenceSession(SRC, providers=["CPUExecutionProvider"]).run(None, {"image": x})[0]
b = ort.InferenceSession(DST, providers=["CPUExecutionProvider"]).run(None, {"image": x})[0]
fa, fb = a.reshape(160, -1).T, b.reshape(160, -1).T
cos = (fa * fb).sum(1) / (np.linalg.norm(fa, axis=1) * np.linalg.norm(fb, axis=1) + 1e-12)
print("shape", b.shape, "max abs diff", float(np.abs(a - b).max()), "per-patch cosine min", float(cos.min()))
