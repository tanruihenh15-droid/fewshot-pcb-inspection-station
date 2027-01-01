#!/usr/bin/env python3
"""Step 3 of the "push the Nano" test: the position-window scoring and the alignment check on the GPU.

What runs where
  GPU (one TensorRT fp32 engine, or ONNX Runtime on the laptop for the check)
    window maps  the best cosine to a reference patch within +-R of the same place, R = 1, 2, 3, for all
                 48 x 48 query patches. Same blocking as Model._best_maps_gemm: the grid is cut into 36 blocks
                 of 8 x 8 queries, each block is one matrix product against its 14 x 14 x k reference
                 neighbourhood, invalid reference patches read -2, the maximum over the k references is
                 taken, and a constant one-hot matrix picks each query's own 7 x 7 window out of the
                 neighbourhood. Exact: the one-hot product adds zeros only.
    confirm maps the 8 self-similarity maps (feature against itself shifted by sh patches) and the 9 maps
                 of the feature against the anchor reference shifted by 0 or sh patches.
  host (numpy, 48 x 48 arrays only)
    the masks, the medians and the threshold of Model.confirm(), and Model._reduce() for each mode, which
    is imported and run unchanged.

The reference bank (5 x 48 x 48 x D) is cut into blocks and copied to the GPU once; per board only the
query features go in (48 x 48 x D) and 3 x 36 x 64 + 17 x 48 x 48 floats come out.

    make the graph (laptop):   python jetson_nano/gpu_scorer.py --make-onnx gpu_score_768.onnx --dim 768
    check it (laptop, ORT):    python jetson_nano/gpu_scorer.py --backend ort --engine gpu_score_768.onnx \\
                                   --dump <frames> --config pi_configs/dino.json --features feat_dino_nano --out <dir> --compare
    build (Nano):              /usr/src/tensorrt/bin/trtexec --onnx=gpu_score_768.onnx --saveEngine=gpu_score_768.engine --workspace=1024
    run (Nano):                python3 gpu_scorer.py --backend trt --engine gpu_score_768.engine --dump frames_ms025 \\
                                   --config dino.json --features feat_dino_ms025 --out score_dino_gpu --compare

--compare also runs the CPU scoring of nano_cpu_stages.py (Model.confirm + Model.window_scores, gemm) on the
same features and reports the largest map difference and every verdict that differs.
Python 3.6 / numpy 1.13 compatible (the Nano's system python3).
"""
import argparse
import csv
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "Raspi")]

G, T, RMAX = 48, 8, 3            # grid, query block, largest window radius
NB = G // T                      # 6 blocks per side
NN = (T + 2 * RMAX) ** 2         # 196 reference positions in a block's neighbourhood
NS = (2 * RMAX + 1) ** 2         # 49 shifts
RADII = (1, 2, 3)
SHIFTS8 = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]   # Model.confirm's loop order
SHIFTS9 = [(0, 0)] + [(dy, dx) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]


# ---------------------------------------------------------------- constants shared by graph and host
def window_select():
    """sel[0, q, n, s] = 1 where query q of a block reads neighbourhood position n at shift s"""
    offs = np.arange(-RMAX, RMAX + 1)
    dy, dx = [a.ravel() for a in np.meshgrid(offs, offs, indexing="ij")]
    sel = np.zeros((1, T * T, NN, NS), np.float32)
    W = T + 2 * RMAX
    for qy in range(T):
        for qx in range(T):
            n = (qy + RMAX + dy) * W + (qx + RMAX + dx)
            sel[0, qy * T + qx, n, np.arange(NS)] = 1.0
    ring = np.maximum(np.abs(dy), np.abs(dx))
    bias = np.stack([np.where(ring <= R, 0.0, -10.0) for R in RADII]).astype(np.float32)
    return sel, bias.reshape(len(RADII), 1, 1, NS)


# ---------------------------------------------------------------- the ONNX graph (opset 12)
def make_onnx(path, D, k, sh):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    sel, bias = window_select()
    P = G + 2 * sh
    nodes, inits = [], []

    def const(name, arr):
        inits.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    def node(op, ins, out, **kw):
        nodes.append(helper.make_node(op, ins, [out], **kw))
        return out

    # window maps
    q = node("Reshape", ["f", const("shp_q5", np.array([NB, T, NB, T, D], np.int64))], "q5")
    q = node("Transpose", [q], "q5t", perm=[0, 2, 1, 3, 4])
    q = node("Reshape", [q, const("shp_q3", np.array([NB * NB, T * T, D], np.int64))], "q")
    s = node("MatMul", [q, "bank"], "sim")                                   # [36, 64, k*196]
    s = node("Reshape", [s, const("shp_s4", np.array([NB * NB, T * T, k, NN], np.int64))], "sim4")
    s = node("Mul", [s, "valid"], "sim_v")
    s = node("Add", [s, "valid_off"], "sim_m")                               # invalid -> -2
    s = node("ReduceMax", [s], "best_k", axes=[2], keepdims=1)               # [36, 64, 1, 196]
    w = node("MatMul", [s, const("sel", sel)], "win")                        # [36, 64, 1, 49]
    w = node("Reshape", [w, const("shp_w", np.array([1, NB * NB, T * T, NS], np.int64))], "win4")
    w = node("Add", [w, const("ring_bias", bias)], "win_r")                  # [3, 36, 64, 49]
    node("ReduceMax", [w], "best", axes=[3], keepdims=0)                     # [3, 36, 64]

    # confirm maps: f padded by sh with zeros, then 8 shifted self products and 9 anchor products
    zh = const("zero_h", np.zeros((sh, G, D), np.float32))
    zw = const("zero_w", np.zeros((P, sh, D), np.float32))
    fp = node("Concat", [zh, "f", zh], "fpad_h", axis=0)
    fp = node("Concat", [zw, fp, zw], "fpad", axis=1)
    outs = []
    for i, (dx, dy) in enumerate(SHIFTS8):
        y0, x0 = sh + dy * sh, sh + dx * sh
        sl = node("Slice", [fp, const("ss%d" % i, np.array([y0, x0], np.int64)),
                            const("se%d" % i, np.array([y0 + G, x0 + G], np.int64)),
                            const("sa%d" % i, np.array([0, 1], np.int64))], "fs%d" % i)
        pr = node("Mul", ["f", sl], "fp%d" % i)
        outs.append(node("ReduceSum", [pr], "self%d" % i, axes=[2], keepdims=1))
    node("Concat", outs, "selfs_hw", axis=2)
    node("Transpose", ["selfs_hw"], "selfs", perm=[2, 0, 1])                # [8, 48, 48]
    outs = []
    for i, (dy, dx) in enumerate(SHIFTS9):
        y0, x0 = sh + dy * sh, sh + dx * sh
        sl = node("Slice", ["anchor", const("as%d" % i, np.array([y0, x0], np.int64)),
                            const("ae%d" % i, np.array([y0 + G, x0 + G], np.int64)),
                            const("aa%d" % i, np.array([0, 1], np.int64))], "an%d" % i)
        pr = node("Mul", ["f", sl], "ap%d" % i)
        outs.append(node("ReduceSum", [pr], "anc%d" % i, axes=[2], keepdims=1))
    node("Concat", outs, "anchors_hw", axis=2)
    node("Transpose", ["anchors_hw"], "anchors", perm=[2, 0, 1])            # [9, 48, 48]

    f32 = TensorProto.FLOAT
    graph = helper.make_graph(
        nodes, "gpu_score",
        [helper.make_tensor_value_info("f", f32, [G, G, D]),
         helper.make_tensor_value_info("bank", f32, [NB * NB, D, k * NN]),
         helper.make_tensor_value_info("valid", f32, [NB * NB, 1, k, NN]),
         helper.make_tensor_value_info("valid_off", f32, [NB * NB, 1, k, NN]),
         helper.make_tensor_value_info("anchor", f32, [P, P, D])],
        [helper.make_tensor_value_info("best", f32, [len(RADII), NB * NB, T * T]),
         helper.make_tensor_value_info("selfs", f32, [len(SHIFTS8), G, G]),
         helper.make_tensor_value_info("anchors", f32, [len(SHIFTS9), G, G])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)], producer_name="gpu_scorer")
    model.ir_version = 7
    onnx.checker.check_model(model)
    onnx.save(model, path)
    print("wrote %s (D %d, k %d, shift %d)" % (path, D, k, sh))


# ---------------------------------------------------------------- host side
def bank_inputs(S, SV, anchor, sh):
    """the per-export constants the engine reads, made once"""
    k, D = S.shape[0], S.shape[-1]
    W = T + 2 * RMAX
    Sp = np.zeros((k, G + 2 * RMAX, G + 2 * RMAX, D), np.float32)
    Sp[:, RMAX:RMAX + G, RMAX:RMAX + G] = S
    Vp = np.zeros((k, G + 2 * RMAX, G + 2 * RMAX), np.float32)
    Vp[:, RMAX:RMAX + G, RMAX:RMAX + G] = SV
    bank = np.empty((NB * NB, D, k * NN), np.float32)
    valid = np.empty((NB * NB, 1, k, NN), np.float32)
    for bi in range(NB):
        for bj in range(NB):
            b = bi * NB + bj
            nb = Sp[:, bi * T:bi * T + W, bj * T:bj * T + W].reshape(k * NN, D)
            bank[b] = nb.T
            valid[b, 0] = Vp[:, bi * T:bi * T + W, bj * T:bj * T + W].reshape(k, NN)
    P = G + 2 * sh
    ap = np.zeros((P, P, D), np.float32)
    ap[sh:sh + G, sh:sh + G] = anchor
    return {"bank": bank, "valid": valid, "valid_off": (valid - 1.0) * 2.0, "anchor": ap}


def best_maps(best):
    """[3, 36, 64] -> {R: [48, 48]}"""
    m = best.reshape(len(RADII), NB, NB, T, T).transpose(0, 1, 3, 2, 4).reshape(len(RADII), G, G)
    return {R: np.ascontiguousarray(m[i]) for i, R in enumerate(RADII)}


def confirm_from_maps(selfs, anchors, pv, reg, sh):
    """Model.confirm() with the products already done"""
    worst = np.full((G, G), -2.0, np.float32)
    for i, (dx, dy) in enumerate(SHIFTS8):
        y0, y1 = max(0, -dy * sh), min(G, G - dy * sh)
        x0, x1 = max(0, -dx * sh), min(G, G - dx * sh)
        if y1 <= y0 or x1 <= x0:
            continue
        worst[y0:y1, x0:x1] = np.maximum(worst[y0:y1, x0:x1], selfs[i, y0:y1, x0:x1])
    distinct = (worst < float(reg["self_sim_max"])) & pv
    ys, xs = np.mgrid[0:G, 0:G]
    cs = []
    for i, (dy, dx) in enumerate(SHIFTS9):
        yy, xx = ys + dy * sh, xs + dx * sh
        ok = distinct & (yy >= 0) & (yy < G) & (xx >= 0) & (xx < G)
        cs.append(float(np.median(anchors[i][ok])) if ok.sum() >= 20 else np.nan)
    c0, rest = cs[0], [c for c in cs[1:] if np.isfinite(c)]
    contrast = (c0 - max(rest)) if (rest and np.isfinite(c0)) else np.nan
    return contrast, bool(np.isfinite(contrast) and contrast >= float(reg["min_contrast"]))


class OrtRunner(object):
    def __init__(self, path, consts):
        import onnxruntime as ort
        self.s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.consts = consts

    def run(self, f):
        o = self.s.run(["best", "selfs", "anchors"], dict(self.consts, f=f))
        return o[0], o[1], o[2]


class TrtRunner(object):
    def __init__(self, path, consts):
        from nano_features import Cuda, TrtEngine
        self.cuda = Cuda()
        self.e = TrtEngine(path, self.cuda)
        for n, a in consts.items():                       # the bank goes to the GPU once
            if tuple(self.e.shape[n]) != a.shape:
                sys.exit("engine input %s is %s, bank is %s" % (n, self.e.shape[n], a.shape))
            self.cuda.to_device(self.e.buf[n], np.ascontiguousarray(a, np.float32))
        self.out = {n: np.empty(self.e.shape[n], np.float32) for n in ("best", "selfs", "anchors")}

    def run(self, f):
        self.cuda.to_device(self.e.buf["f"], np.ascontiguousarray(f, np.float32))
        self.e.run()
        for n, h in self.out.items():
            self.cuda.to_host(h, self.e.buf[n])
        return self.out["best"], self.out["selfs"], self.out["anchors"]


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make-onnx", metavar="PATH")
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--backend", choices=["ort", "trt"])
    ap.add_argument("--engine")
    ap.add_argument("--dump", help="registered frames folder (manifest.json, <frame>_pv.npy)")
    ap.add_argument("--config")
    ap.add_argument("--features")
    ap.add_argument("--out")
    ap.add_argument("--compare", action="store_true", help="also score on the CPU and compare")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    if a.make_onnx:
        make_onnx(a.make_onnx, a.dim, a.k, sh=max(1, int(round(0.15 * G))))
        return

    import nano_cpu_stages as N                  # Model built the way nano_cpu_stages.py builds it
    cfg = json.load(open(a.config))
    reg = cfg["registration"]
    sh = max(1, int(round(float(reg["contrast_shift_frac"]) * G)))
    man = json.load(open(os.path.join(a.dump, "manifest.json")))
    items = {it["file"]: it for it in man["items"] if it.get("frame")}

    class Args(object):
        scorer, matcher, sift_nfeatures, sift_scale = "gemm", None, 0, 1.0
    m = N.build(cfg, Args(), None)

    def feat(it):
        return np.load(os.path.join(a.features, it["frame"].replace(".png", "_f.npy"))).astype(np.float32)

    def pvof(it):
        return np.load(os.path.join(a.dump, it["frame"].replace(".png", "_pv.npy")))

    supports = [os.path.basename(s) for s in cfg["supports"]]
    S = np.stack([feat(items[s]) for s in supports])
    V = np.stack([pvof(items[s]) for s in supports])
    m.thr = N.loo(m, S, V)                        # rule A3 thresholds, once, on the CPU
    m.S, m.SV, m.anchor_feat = S, V, S[0]
    t0 = time.perf_counter()
    consts = bank_inputs(S, V, S[0], sh)
    runner = (TrtRunner if a.backend == "trt" else OrtRunner)(a.engine, consts)
    print("bank %d refs, D %d, A3 %s, setup %.0f ms, backend %s"
          % (len(S), S.shape[-1], {k_: round(v, 4) for k_, v in m.thr.items()}, (time.perf_counter() - t0) * 1e3,
             a.backend))

    test = sorted((it for it in items.values() if re.match(r"D\d+_test_\w+$", it["set"])),
                  key=lambda x: (x["set"], x["file"]))
    if a.limit:
        test = test[:a.limit]
    rows, worst_map, worst_c = [], 0.0, 0.0
    for n, it in enumerate([test[0]] * 3 + test):
        warm = n < 3
        f, pv = feat(it), pvof(it)
        t0 = time.perf_counter()
        best, selfs, anchors = runner.run(f)
        t1 = time.perf_counter()
        contrast, ok = confirm_from_maps(selfs, anchors, pv, reg, sh)
        maps = best_maps(best)
        ws = {md: m._reduce(maps[int(md[1])], pv) for md in m.modes}
        s = max(raw / max(m.thr[k_], 1e-9) for k_, (raw, _) in ws.items())
        t2 = time.perf_counter()
        r = {"file": it["file"], "set": it["set"], "verdict": "INVALID" if not ok else ("NG" if s > 1.0 else "OK"),
             "score": "%.5f" % s, "ms_gpu": "%.1f" % ((t1 - t0) * 1e3), "ms_host": "%.1f" % ((t2 - t1) * 1e3)}
        if a.compare:
            t3 = time.perf_counter()
            c_cpu, ok_cpu = m.confirm(f, pv)
            ref = m._best_maps(f, list(RADII))
            ws_c = {md: m._reduce(ref[int(md[1])], pv) for md in m.modes}
            s_c = max(raw / max(m.thr[k_], 1e-9) for k_, (raw, _) in ws_c.items())
            r["ms_cpu"] = "%.1f" % ((time.perf_counter() - t3) * 1e3)
            r["cpu_verdict"] = "INVALID" if not ok_cpu else ("NG" if s_c > 1.0 else "OK")
            r["cpu_score"] = "%.5f" % s_c
            r["map_maxdiff"] = max(float(np.abs(maps[R] - ref[R]).max()) for R in RADII)
            r["contrast_diff"] = abs(contrast - c_cpu) if np.isfinite(contrast) and np.isfinite(c_cpu) else 0.0
            worst_map, worst_c = max(worst_map, r["map_maxdiff"]), max(worst_c, r["contrast_diff"])
        if not warm:
            rows.append(r)
        if len(rows) and len(rows) % 100 == 0 and not warm:
            print("%d/%d" % (len(rows), len(test)))
            sys.stdout.flush()

    os.makedirs(a.out, exist_ok=True)
    keys = ["file", "set", "verdict", "score", "ms_gpu", "ms_host", "ms_cpu", "cpu_verdict", "cpu_score",
            "map_maxdiff", "contrast_diff"]
    with open(os.path.join(a.out, "cpu_stages.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    def med(c):
        return float(np.median([float(r[c]) for r in rows]))
    print("median ms over %d frames: gpu (copy in, run, copy out) %.1f, host %.1f, total %.1f"
          % (len(rows), med("ms_gpu"), med("ms_host"), med("ms_gpu") + med("ms_host")))
    print("verdicts NG %d, OK %d, INVALID %d; written %s/cpu_stages.csv"
          % tuple([sum(r["verdict"] == v for r in rows) for v in ("NG", "OK", "INVALID")] + [a.out]))
    if a.compare:
        diff = [r for r in rows if r["verdict"] != r["cpu_verdict"]]
        print("vs CPU scoring (median %.1f ms): verdicts differ %d/%d, largest map diff %.2e, contrast diff %.2e"
              % (med("ms_cpu"), len(diff), len(rows), worst_map, worst_c))
        for r in diff[:10]:
            print("  %s %s gpu %s %s cpu %s %s" % (r["set"], r["file"], r["verdict"], r["score"], r["cpu_verdict"],
                                                  r["cpu_score"]))


if __name__ == "__main__":
    main()
