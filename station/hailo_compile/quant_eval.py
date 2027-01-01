#!/usr/bin/env python3
"""Step 2b, the accuracy gate: does the Hailo-quantised backbone still separate the boards?

Three backbones see the same registered frames (backbone_inputs/, dumped on the Pi by
Raspi/dump_backbone_inputs.py):

    ort_fp32     dinov3_s16_768_hailo.onnx in onnxruntime - verified equal to the deployed graph
                 (per-token cosine >= 0.9999998), so this IS the device's fp32 result
    hailo_fp     the parsed HAR in the DFC emulator, full precision after the pre-quantisation
                 passes - a plumbing check, it should match ort_fp32 almost exactly
    hailo_q      the quantised HAR in the DFC emulator, bit-exact to what the chip will compute

Each is scored the way the device scores: a bank built from THAT backbone's features of the five
references (as rebuild_bank.py does), thresholds by rule A3 (max leave-one-out, no margin), then
inference_onnx.Model's own confirm() / window_scores() and the pass line 1.0. The scoring code is
imported, not re-written. ort_fp32 on the v3 sets must reproduce the shipped v3 result; if it does
not, the harness is wrong and nothing else here means anything.

    python quant_eval.py --inputs backbone_inputs --har dinov3_s16_768_hailo_quantized.har
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference_onnx import Model  # noqa: E402  (copied from Raspi/, scoring methods only)

PREFIX, HD = 5, 384
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
V3_SUPPORTS = ("0004", "0000", "0001", "0010", "0014")
EVAL = {"v3": ("v3_support", "v3_normal", "v3_defect"),
        "new": ("new_support", "new_normal", "new_defect")}


# ------------------------------------------------------------------ features
def host_tail(x9, x11, norms):
    """final LayerNorm on each tap, drop the 5 prefix tokens, concat, L2 - as the device graph did"""
    def ln(x, w, b, eps):
        mu = x.mean(-1, keepdims=True)
        var = ((x - mu) ** 2).mean(-1, keepdims=True)
        return (x - mu) / np.sqrt(var + eps) * w + b
    f = np.concatenate([ln(x9, *norms[0])[PREFIX:], ln(x11, *norms[1])[PREFIX:]], axis=-1)
    f = f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-12)
    return f.reshape(48, 48, -1).astype(np.float32)


def final_norms():
    """the two final LayerNorms, read from the original export the rewrite was validated against"""
    import onnx
    from onnx import numpy_helper
    m = onnx.load("dinov3_768_sim.onnx")
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    out = []
    for name in ("/norm/LayerNormalization", "/norm_1/LayerNormalization"):
        n = next(x for x in m.graph.node if x.name == name)
        eps = next((onnx.helper.get_attribute_value(a) for a in n.attribute if a.name == "epsilon"), 1e-5)
        out.append((init[n.input[1]].astype(np.float32), init[n.input[2]].astype(np.float32), float(eps)))
    return out


class OrtFP32:
    name = "ort_fp32"

    def __init__(self, norms):
        import onnxruntime as ort
        self.s = ort.InferenceSession("dinov3_s16_768_hailo.onnx", providers=["CPUExecutionProvider"])
        self.norms = norms

    def __call__(self, rgb):
        x = ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        o = dict(zip([v.name for v in self.s.get_outputs()], self.s.run(None, {"image": x})))
        return host_tail(o["x9"][0], o["x11"][0], self.norms), (o["x9"][0], o["x11"][0])


class HailoEmu:
    def __init__(self, har, context, norms, ref):
        from hailo_sdk_client import ClientRunner, InferenceContext
        self.name = "hailo_q" if context == "quantized" else "hailo_fp"
        self.runner = ClientRunner(har=har)
        # the float check uses the PARSED har natively: SDK_FP_OPTIMIZED needs a har that has been
        # through optimize(), and the first run (10-03) died on exactly that
        self.ctx_kind = InferenceContext.SDK_QUANTIZED if context == "quantized" else InferenceContext.SDK_NATIVE
        self.norms, self.ref, self.order = norms, ref, None

    def run_raw(self, rgb):
        with self.runner.infer_context(self.ctx_kind) as ctx:
            out = self.runner.infer(ctx, rgb[None].astype(np.float32))
        if isinstance(out, dict):
            out = list(out.values())
        return [np.asarray(o).reshape(-1, HD) for o in out]

    def __call__(self, rgb):
        outs = self.run_raw(rgb)
        if self.order is None:
            # which output is x9 and which x11: match them to the fp32 taps of the same frame once
            r9, r11 = self.ref(rgb)[1]

            def cos(a, b):
                return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
            straight = cos(outs[0], r9) + cos(outs[1], r11)
            swapped = cos(outs[1], r9) + cos(outs[0], r11)
            self.order = (0, 1) if straight >= swapped else (1, 0)
            print(f"  [{self.name}] output order {self.order}, shapes {[o.shape for o in outs]}")
        x9, x11 = outs[self.order[0]], outs[self.order[1]]
        return host_tail(x9, x11, self.norms), (x9, x11)


# ------------------------------------------------------------------ scoring
def scorer(cfg):
    """inference_onnx.Model without its __init__: only the state the scoring methods read"""
    m = Model.__new__(Model)
    sc = cfg["scoring"]
    m.cfg, m.grid, m.size = cfg, int(cfg["grid"]), int(cfg["image_size"])
    m.modes, m.edge, m.topk = list(sc["modes"]), int(sc.get("edge_rings", 0)), int(sc["top_k"])
    m.tile, m.reg = int(sc.get("tile", 0)), cfg["registration"]
    return m


def loo(m, S, V):
    """rule A3, identical to rebuild_bank.loo_thresholds"""
    per = {k: [] for k in m.modes}
    for i in range(len(S)):
        others = [j for j in range(len(S)) if j != i]
        m.S, m.SV = S[others], V[others]
        for k, (raw, _) in m.window_scores(S[i], V[i]).items():
            per[k].append(float(raw))
    return {k: max(v) for k, v in per.items()}


def judge(m, f, pv):
    contrast, ok = m.confirm(f, pv)
    if not ok:
        return "INVALID", np.nan
    s = max(raw / max(m.thr[k], 1e-9) for k, (raw, _) in m.window_scores(f, pv).items())
    return ("NG" if s > 1.0 else "OK"), float(s)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="backbone_inputs")
    ap.add_argument("--har", default="dinov3_s16_768_hailo_quantized.har")
    ap.add_argument("--parsed", default="dinov3_s16_768_hailo_parsed.har")
    ap.add_argument("--backends", nargs="+", default=["ort_fp32", "hailo_fp", "hailo_q"])
    ap.add_argument("--cache", default="quant_eval_cache.npz")
    ap.add_argument("--fp-frames", type=int, default=4,
                    help="hailo_fp is only a plumbing check: run it on this many frames, cosine only")
    a = ap.parse_args()

    man = json.load(open(os.path.join(a.inputs, "manifest.json")))
    cfg = json.load(open(os.path.join(a.inputs, "pi_config.json")))
    sets = {}
    for it in man["items"]:
        if it.get("frame"):
            sets.setdefault(it["set"], []).append(it["frame"])
    # The v3 bank is NOT every photo in support_5shot (that folder holds 10). pi_export_v3's config
    # names none, so use the install-procedure set recorded for board_v2: indices 0000 0001 0004
    # 0010 0014, anchor 0004. The anchor goes first, because Model sets anchor_feat = S[0].
    if "v3_support" in sets:
        def idx(fr):
            return os.path.splitext(os.path.basename(fr))[0].rsplit("_", 1)[-1]
        pick = [next((fr for fr in sets["v3_support"] if idx(fr) == i), None) for i in V3_SUPPORTS]
        if None in pick:
            sys.exit(f"v3_support lacks one of {V3_SUPPORTS}: {sorted(map(idx, sets['v3_support']))}")
        sets["v3_support"] = pick
        print("v3 bank (anchor first): " + ", ".join(os.path.basename(f) for f in pick))
    print("sets: " + ", ".join(f"{k} {len(v)}" for k, v in sorted(sets.items())))

    needed = sorted({s for trio in EVAL.values() for s in trio if s in sets})
    frames = {s: [cv2.imread(os.path.join(a.inputs, fr))[:, :, ::-1] for fr in sets[s]] for s in needed}
    pvs = {s: [np.load(os.path.join(a.inputs, fr.replace(".png", "_pv.npy"))) for fr in sets[s]] for s in needed}

    norms = final_norms()
    ref = OrtFP32(norms)
    cache = dict(np.load(a.cache, allow_pickle=True)) if os.path.exists(a.cache) else {}
    feats = {}
    for bname in a.backends:
        if bname == "ort_fp32":
            be = ref
        else:
            be = HailoEmu(a.har if bname == "hailo_q" else a.parsed,
                          "quantized" if bname == "hailo_q" else "fp", norms, ref)
        feats[bname] = {}
        for s in needed:
            todo = frames[s]
            if bname == "hailo_fp":
                if s != needed[0]:
                    continue
                todo = todo[:a.fp_frames]
            key = f"{bname}|{s}"
            if key in cache:
                feats[bname][s] = list(cache[key])
                continue
            t0 = time.time()
            feats[bname][s] = [be(rgb)[0] for rgb in todo]
            cache[key] = np.stack(feats[bname][s])
            np.savez(a.cache, **cache)
            print(f"  {bname:<9} {s:<12} {len(todo)} frames  {(time.time() - t0) / len(todo):.1f} s/frame", flush=True)

    # ---- feature fidelity against the device's fp32
    print("\nper-patch cosine against ort_fp32 (all evaluated frames)")
    print(f"  {'backend':<10}{'median':>10}{'5th pct':>10}{'min':>10}")
    for bname in a.backends:
        if bname == "ort_fp32":
            continue
        c = np.concatenate([(np.stack(feats[bname][s]) * np.stack(feats["ort_fp32"][s][:len(feats[bname][s])])).sum(-1).ravel()
                            for s in feats[bname]])
        print(f"  {bname:<10}{np.median(c):10.4f}{np.percentile(c, 5):10.4f}{c.min():10.4f}")
    print("  (2026-10-01 onnxruntime static int8 for comparison: median 0.5049, 5th pct 0.2800)")

    # ---- verdicts, scored the device's way
    for tag, (sup, nor, dfc) in EVAL.items():
        if not all(x in sets for x in (sup, nor, dfc)):
            continue
        print(f"\n{tag}: bank {sup} ({len(sets[sup])}), normals {nor} ({len(sets[nor])}), defects {dfc} ({len(sets[dfc])})")
        print(f"  {'backend':<10}{'thresholds':<26}{'FP':>6}{'recall':>8}{'inval':>7}"
              f"{'normal max':>12}{'defect min':>12}{'margin':>9}")
        for bname in [b for b in a.backends if b != "hailo_fp"]:
            m = scorer(cfg)
            S = np.stack(feats[bname][sup]).astype(np.float32)
            V = np.stack(pvs[sup])
            m.thr = loo(m, S, V)
            m.S, m.SV, m.anchor_feat = S, V, S[0]
            rn = [judge(m, f, pv) for f, pv in zip(feats[bname][nor], pvs[nor])]
            rd = [judge(m, f, pv) for f, pv in zip(feats[bname][dfc], pvs[dfc])]
            fp = sum(v == "NG" for v, _ in rn)
            tp = sum(v == "NG" for v, _ in rd)
            inval = sum(v == "INVALID" for v, _ in rn + rd)
            nmax = np.nanmax([s for _, s in rn]) if rn else np.nan
            dmin = np.nanmin([s for _, s in rd]) if rd else np.nan
            thr = " ".join(f"{m.thr[k]:.4f}" for k in m.modes)
            print(f"  {bname:<10}{thr:<26}{f'{fp}/{len(rn)}':>6}{f'{tp}/{len(rd)}':>8}{inval:>7}"
                  f"{nmax:12.3f}{dmin:12.3f}{dmin - nmax:9.3f}")


if __name__ == "__main__":
    main()
