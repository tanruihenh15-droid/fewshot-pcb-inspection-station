#!/usr/bin/env python3
"""Patch features of the registered board frames, on the Jetson Nano (TensorRT) or on the laptop (ONNX Runtime).

The stage-by-stage Nano test: the Pi already did board detection and SIFT registration and saved the
768 x 768 frames (Raspi/dump_backbone_inputs.py). This runs only the backbone and the host post-processing,
exactly as Raspi/inference_onnx.py defines them, and saves one feature file per frame:

    wrn     ImageNet-normalised input, layer3 [1024, 48, 48], 3x3 average (zero pad, / 9) + L2
    effb4   ImageNet-normalised input, stride-16 stage [160, 48, 48], same post-processing
    dinov3  input in 0..1 (the graph normalises), block 0 then blocks 1-11, final LayerNorm on
            taps 9 and 11, drop the 5 prefix tokens, concat to 768, L2

    <out>/<set>/<stem>_f.npy    [48, 48, C] float16
    <out>/timing.csv            per frame: pre, backbone (copy in, run, copy out), post, total ms
    <out>/info.json             backend, engines, frames

Scoring is done on the laptop by score_nano_features.py. The same script with --backend ort makes
the fp32 control on the laptop from the same frames, so the two differ only in the backbone runtime.

Runs on Python 3.6 (JetPack 4.6). TensorRT comes with JetPack; device memory is handled through
libcudart with ctypes, so pycuda is not needed.

On the Nano:
    python3 nano_features.py --backbone wrn --engine wrn.engine --frames nano_frames --out feat_wrn_nano
    python3 nano_features.py --backbone dinov3 --engine dino_b0.engine dino_b1_11.engine \\
        --norms dinov3_norms.npz --frames nano_frames --out feat_dino_nano
On the laptop (fp32 control, the graphs the Pi runs; DINOv3 is the deployed single graph):
    python jetson_nano/nano_features.py --backend ort --backbone wrn --engine wrn50_l3.onnx ...
    python jetson_nano/nano_features.py --backend ort --backbone dinov3         --engine kaggle_fp16_check/dinov3_768_sim.onnx ...
"""
import argparse
import ctypes
import json
import os
import sys
import time

import cv2
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
PREFIX = 5          # DINOv3: CLS + 4 register tokens before the 48 x 48 patch tokens
WARMUP = 3


# ---------------------------------------------------------------- post-processing (as on the Pi)
def cnn_post(raw_chw):
    """[C, 48, 48] raw stage output -> [48, 48, C]: 3x3 local average with zero padding, / 9, then L2"""
    f = np.ascontiguousarray(np.asarray(raw_chw, np.float32).transpose(1, 2, 0))
    h, w, c = f.shape
    p = np.zeros((h + 2, w + 2, c), np.float32)
    p[1:-1, 1:-1] = f
    v = p[:-2] + p[1:-1]
    v += p[2:]
    s = v[:, :-2] + v[:, 1:-1]
    s += v[:, 2:]
    s /= 9.0
    return s / np.maximum(np.linalg.norm(s, axis=-1, keepdims=True), 1e-12)


def dino_post(x9, x11, norms):
    """final LayerNorm on taps 9 and 11, drop the prefix tokens, concat, L2 -> [48, 48, 768]"""
    def ln(x, w, b, eps):
        mu = x.mean(-1, keepdims=True)
        var = ((x - mu) ** 2).mean(-1, keepdims=True)
        return (x - mu) / np.sqrt(var + eps) * w + b
    f = np.concatenate([ln(x9, *norms[0])[PREFIX:], ln(x11, *norms[1])[PREFIX:]], axis=-1)
    f = f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-12)
    return f.reshape(48, 48, -1).astype(np.float32)


def load_norms(path):
    z = np.load(path)
    return [(z["w9"], z["b9"], float(z["eps9"])), (z["w11"], z["b11"], float(z["eps11"]))]


def model_input(bgr, kind):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if kind != "dinov3":
        rgb = (rgb - MEAN) / STD
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)


# ---------------------------------------------------------------- TensorRT through libcudart
class Cuda:
    H2D, D2H = 1, 2

    def __init__(self):
        for name in ("libcudart.so", "/usr/local/cuda/lib64/libcudart.so"):
            try:
                self.lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        else:
            sys.exit("libcudart.so not found - is this the Jetson with JetPack?")
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.lib.cudaFree.argtypes = [ctypes.c_void_p]

    def check(self, err, what):
        if err != 0:
            sys.exit("CUDA error %d in %s" % (err, what))

    def malloc(self, nbytes):
        p = ctypes.c_void_p()
        self.check(self.lib.cudaMalloc(ctypes.byref(p), nbytes), "cudaMalloc")
        return p

    def to_device(self, dev, arr):
        self.check(self.lib.cudaMemcpy(dev, arr.ctypes.data_as(ctypes.c_void_p), arr.nbytes, self.H2D), "copy in")

    def to_host(self, arr, dev):
        self.check(self.lib.cudaMemcpy(arr.ctypes.data_as(ctypes.c_void_p), dev, arr.nbytes, self.D2H), "copy out")


class TrtEngine:
    def __init__(self, path, cuda, shared=None):
        import tensorrt as trt
        logger = trt.Logger(trt.Logger.WARNING)
        with open(path, "rb") as f, trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        if self.engine is None:
            sys.exit("could not load %s - was it built on this Nano with this TensorRT?" % path)
        self.ctx = self.engine.create_execution_context()
        self.buf, self.shape, self.inputs, self.outputs = {}, {}, [], []
        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            shape = tuple(self.engine.get_binding_shape(i))
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            if dtype != np.float32:
                sys.exit("%s: binding %s is %s, expected float32 input/output" % (path, name, dtype))
            self.shape[name] = shape
            nbytes = int(np.prod(shape)) * 4
            # a tensor another engine already holds on the GPU is reused, so x0 never leaves the GPU
            self.buf[name] = shared[name] if shared and name in shared else cuda.malloc(nbytes)
            (self.inputs if self.engine.binding_is_input(i) else self.outputs).append(name)
        self.order = [self.engine.get_binding_name(i) for i in range(self.engine.num_bindings)]

    def run(self):
        if not self.ctx.execute_v2([int(self.buf[n].value) for n in self.order]):
            sys.exit("TensorRT execute_v2 failed")


class TrtBackbone:
    def __init__(self, kind, engines, norms):
        self.kind, self.cuda, self.norms = kind, Cuda(), norms
        self.e = [TrtEngine(engines[0], self.cuda)]
        if kind == "dinov3":
            self.e.append(TrtEngine(engines[1], self.cuda, shared=self.e[0].buf))
        first, last = self.e[0], self.e[-1]
        self.in_name = first.inputs[0]
        self.host_out = {n: np.empty(last.shape[n], np.float32) for n in last.outputs}
        print("engines:", ", ".join("%s in %s out %s" % (os.path.basename(p), e.inputs, e.outputs)
                                    for p, e in zip(engines, self.e)))

    def raw(self, x):
        self.cuda.to_device(self.e[0].buf[self.in_name], x)
        for e in self.e:
            e.run()
        for n, h in self.host_out.items():
            self.cuda.to_host(h, self.e[-1].buf[n])
        return self.host_out


class OrtBackbone:
    def __init__(self, kind, models, norms, threads):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.kind, self.norms = kind, norms
        self.s = [ort.InferenceSession(p, so, providers=["CPUExecutionProvider"]) for p in models]

    def raw(self, x):
        o = self.s[0].run(None, {self.s[0].get_inputs()[0].name: x})
        names = [v.name for v in self.s[0].get_outputs()]
        if self.kind == "dinov3" and len(self.s) == 2:
            o = self.s[1].run(None, {self.s[1].get_inputs()[0].name: o[0]})
            names = [v.name for v in self.s[1].get_outputs()]
        return dict(zip(names, o))


def post(kind, out, norms):
    if "patches" in out:                                 # the deployed graph does the tail itself
        return np.asarray(out["patches"][0], np.float32).reshape(48, 48, -1)
    if kind == "dinov3":
        return dino_post(out["x9"][0], out["x11"][0], norms)
    return cnn_post(next(iter(out.values()))[0])


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=["wrn", "effb4", "dinov3"])
    ap.add_argument("--engine", nargs="+", required=True,
                    help="TensorRT engine(s), or .onnx with --backend ort; dinov3 takes block 0 then blocks 1-11")
    ap.add_argument("--backend", default="trt", choices=["trt", "ort"])
    ap.add_argument("--norms", help="dinov3_norms.npz (dinov3 only)")
    ap.add_argument("--frames", required=True, help="folder with manifest.json and the registered frames")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="test,ref5_L3b",
                    help="comma-separated: a set name, or 'test' for every D*_test_* set")
    ap.add_argument("--threads", type=int, default=0, help="ONNX Runtime threads (--backend ort)")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many frames (a quick check)")
    a = ap.parse_args()

    deployed = a.backbone == "dinov3" and a.backend == "ort" and len(a.engine) == 1
    if (a.backbone == "dinov3" and not deployed) != (len(a.engine) == 2):
        sys.exit("dinov3 takes two engines (block 0, blocks 1-11), or with --backend ort the deployed "
                 "dinov3_768_sim.onnx alone; wrn and effb4 take one")
    norms = None
    if a.backbone == "dinov3" and not deployed:
        if not a.norms:
            sys.exit("dinov3 needs --norms dinov3_norms.npz")
        norms = load_norms(a.norms)

    man = json.load(open(os.path.join(a.frames, "manifest.json")))
    want = a.sets.split(",")
    items = [it for it in man["items"] if it.get("frame") and
             (it["set"] in want or ("test" in want and "_test_" in it["set"]))]
    if a.limit:
        items = items[:a.limit]
    if not items:
        sys.exit("no frames selected from %s" % a.frames)

    be = (TrtBackbone(a.backbone, a.engine, norms) if a.backend == "trt"
          else OrtBackbone(a.backbone, a.engine, norms, a.threads))
    os.makedirs(a.out, exist_ok=True)

    first = cv2.imread(os.path.join(a.frames, items[0]["frame"]))
    if first is None or first.shape != (768, 768, 3):
        sys.exit("first frame unreadable or not 768 x 768: %s" % items[0]["frame"])
    x = model_input(first, a.backbone)
    for _ in range(WARMUP):
        post(a.backbone, be.raw(x), norms)

    rows, t_all = [], time.time()
    timing = os.path.join(a.out, "timing.csv")
    for i, it in enumerate(items):
        dst = os.path.join(a.out, it["frame"].replace(".png", "_f.npy"))
        if os.path.exists(dst):
            continue                                    # resumable: a finished frame is kept
        bgr = cv2.imread(os.path.join(a.frames, it["frame"]))
        if bgr is None:
            sys.exit("unreadable frame %s" % it["frame"])
        t0 = time.perf_counter()
        x = model_input(bgr, a.backbone)
        t1 = time.perf_counter()
        out = be.raw(x)
        t2 = time.perf_counter()
        f = post(a.backbone, out, norms)
        t3 = time.perf_counter()
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        np.save(dst, f.astype(np.float16))
        rows.append((it["set"], it["file"], (t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000, (t3 - t0) * 1000))
        if (i + 1) % 25 == 0 or i + 1 == len(items):
            el = time.time() - t_all
            print("  %d/%d frames  %.0f s" % (i + 1, len(items), el), flush=True)

    new = not os.path.exists(timing)
    with open(timing, "a") as fh:
        if new:
            fh.write("set,file,ms_pre,ms_backbone,ms_post,ms_total\n")
        for r in rows:
            fh.write("%s,%s,%.2f,%.2f,%.2f,%.2f\n" % r)
    json.dump({"backbone": a.backbone, "backend": a.backend, "engines": [os.path.basename(e) for e in a.engine],
               "frames": len(items), "made": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(os.path.join(a.out, "info.json"), "w"), indent=1)
    if rows:
        ms = np.array([r[2:] for r in rows])
        print("median ms  pre %.1f  backbone %.1f  post %.1f  total %.1f  (%d frames this run)"
              % tuple(np.median(ms, 0).tolist() + [len(rows)]))
    print("written", a.out)


if __name__ == "__main__":
    main()
