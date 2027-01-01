"""Rewrite the DINOv3 split models for TensorRT 8.2 (JetPack 4.6, Jetson Nano P3450).

Run on the laptop from the FYP Project folder:  python jetson_nano/convert_dinov3_op13.py
Sources in kaggle_fp16_check/ are only read, never modified.

Outputs (both FLOAT at opset 13 / IR 7):
  dinov3_block0_op13.onnx   block 0, build WITHOUT --fp16 (it overflows fp16)
  dinov3_b1_11_op13.onnx    blocks 1-11, build WITH --fp16

b1_11 is stored as FLOAT16, so it is lifted back to FLOAT here (trtexec --fp16 does the
reduction on the device). LayerNormalization only exists from opset 17, so each node is
expanded into opset 13 primitives. A float32 graph also keeps ONNX-TRT's fp16 parser out of it.
"""
import os
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(HERE, "..", "kaggle_fp16_check")
ALLOWED = {"Add", "MatMul", "Mul", "Transpose", "Reshape", "Gather", "Div", "Sub", "Conv",
           "Concat", "Softmax", "Erf", "ReduceMean", "ReduceMax", "Abs", "Sqrt"}


def to_float32(t):
    if t.data_type != TensorProto.FLOAT16:
        return t
    return numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float32), t.name)


def expand_layernorm(n, i):
    """X -> (y - mean(y)) / sqrt(var(y) + eps) * scale + bias, where y = X / (max|X| + tiny).

    Per-token rescale first: the block activations reach |x| ~ 1400, so a plain (x - mean)^2
    overflows fp16 (limit 65504) and the sum inside mean(x) can too. The rescale does not change
    the result, because layer norm is invariant to a positive scale on its input.
    """
    a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
    assert a.get("axis", -1) in (-1, 2), a
    assert len(n.output) == 1, n.output
    tiny_name, eps_name = f"ln{i}_tiny", f"ln{i}_eps"
    tiny = numpy_helper.from_array(np.array(1e-3, dtype=np.float32), tiny_name)
    eps = numpy_helper.from_array(np.array(1e-7, dtype=np.float32), eps_name)  # y is unit-peak, so only a 0/0 guard
    x, p = n.input[0], f"ln{i}_"
    nodes = [
        helper.make_node("Abs", [x], [p + "abs"]),
        helper.make_node("ReduceMax", [p + "abs"], [p + "peak"], axes=[-1], keepdims=1),
        helper.make_node("Add", [p + "peak", tiny_name], [p + "s"]),
        helper.make_node("Div", [x, p + "s"], [p + "y"]),
        helper.make_node("ReduceMean", [p + "y"], [p + "mean"], axes=[-1], keepdims=1),
        helper.make_node("Sub", [p + "y", p + "mean"], [p + "d"]),
        helper.make_node("Mul", [p + "d", p + "d"], [p + "d2"]),
        helper.make_node("ReduceMean", [p + "d2"], [p + "var"], axes=[-1], keepdims=1),
        helper.make_node("Add", [p + "var", eps_name], [p + "var_eps"]),
        helper.make_node("Sqrt", [p + "var_eps"], [p + "std"]),
        helper.make_node("Div", [p + "d", p + "std"], [p + "norm"]),
    ]
    last = p + "norm"
    if len(n.input) > 1 and n.input[1]:
        nodes.append(helper.make_node("Mul", [last, n.input[1]], [p + "scaled"]))
        last = p + "scaled"
    if len(n.input) > 2 and n.input[2]:
        nodes.append(helper.make_node("Add", [last, n.input[2]], [p + "biased"]))
        last = p + "biased"
    nodes.append(helper.make_node("Identity", [last], [n.output[0]]))
    return nodes, [tiny, eps]


def convert(src, dst):
    m = onnx.load(src)
    g = m.graph
    inits = [to_float32(t) for t in g.initializer]
    del g.initializer[:]
    g.initializer.extend(inits)
    for vi in list(g.input) + list(g.output):
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT16:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT
    del g.value_info[:]

    nodes, count = [], 0
    for n in g.node:
        if n.op_type == "LayerNormalization":
            new, constants = expand_layernorm(n, count)
            nodes.extend(new)
            g.initializer.extend(constants)
            count += 1
            continue
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    a.t.CopyFrom(to_float32(a.t))
        if n.op_type == "Reshape":
            assert all(a.name != "allowzero" or a.i == 0 for a in n.attribute), n.name
            del n.attribute[:]
        nodes.append(n)
    del g.node[:]
    g.node.extend(nodes)

    # The Identity after each expansion keeps the original tensor names; bypassing would need
    # a rename pass, and TRT folds Identity anyway.
    ops = {n.op_type for n in g.node} - {"Identity", "Constant"}
    assert ops <= ALLOWED, ops - ALLOWED
    m.opset_import[0].version = 13
    m.ir_version = 7  # TRT 8.2's bundled ONNX parser predates IR 8
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print("saved", dst, "LN expanded:", count, "nodes:", len(g.node))


def cosine(a, b):
    a, b = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def run(path, name, x):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"]).run(None, {name: x})


b0_src = os.path.join(SRC_DIR, "dinov3_block0_cpu.onnx")
b1_src = os.path.join(SRC_DIR, "dinov3_b1_11_fp16.onnx")
b0_dst = os.path.join(HERE, "dinov3_block0_op13.onnx")
b1_dst = os.path.join(HERE, "dinov3_b1_11_op13.onnx")
convert(b0_src, b0_dst)
convert(b1_src, b1_dst)

# Same input through old and new on CPU. A smooth image, not noise: closer to real activations.
yy, xx = np.mgrid[0:768, 0:768].astype(np.float32) / 767
x = np.stack([xx, yy, 0.5 * (xx + yy)])[None] * 2 - 1
x0_old = run(b0_src, "image", x.astype(np.float32))[0]
x0_new = run(b0_dst, "image", x.astype(np.float32))[0]
print("block0  max abs diff", float(np.abs(x0_old - x0_new).max()),
      "cosine min", float(cosine(x0_old, x0_new).min()),
      "|x0| max", float(np.abs(x0_new).max()))

old = run(b1_src, "x0", x0_old.astype(np.float16))
new = run(b1_dst, "x0", x0_new)
for name, o, n in zip(("x9", "x11"), old, new):
    print(name, "max abs diff", float(np.abs(o.astype(np.float32) - n).max()),
          "cosine median", float(np.median(cosine(o.astype(np.float32), n))),
          "min", float(cosine(o.astype(np.float32), n).min()),
          "|x| max", float(np.abs(n).max()))


def ln_true(x):
    return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)


def ln_fp16(x, rescale):
    """Layer norm computed step by step in real fp16 (overflows to inf like a GPU would)."""
    h = np.float16
    x = x.astype(h)
    if rescale:
        x = x / (np.abs(x).max(-1, keepdims=True) + h(1e-3))
    d = x - x.mean(-1, keepdims=True, dtype=h)
    var = (d * d).mean(-1, keepdims=True, dtype=h)
    return d / np.sqrt(var + h(1e-7))


# The T4 fp16 pass used native LayerNormalization, so it does not cover this expansion.
for name, f in zip(("x9", "x11"), new):
    true = ln_true(f.astype(np.float64)).astype(np.float32)
    for label, rescale in (("plain", False), ("rescaled", True)):
        out = ln_fp16(f, rescale).astype(np.float32)
        bad = int((~np.isfinite(out)).any(-1).sum())
        c = cosine(true, np.nan_to_num(out))
        print(name, f"fp16 LN {label:8s} tokens with inf/nan {bad}/{len(c)}, tokens with cosine<0.99 "
              f"{int((c < 0.99).sum())}, median {float(np.median(c)):.6f}, min {float(c.min()):.6f}")
