#!/usr/bin/env python3
"""WRN50-layer3 on the Hailo-8: does the QUANTISED backbone keep the verdicts?

    ort_fp32   wrn50_l3.onnx in onnxruntime (must reproduce the Kaggle step-0 result:
               v3 0/27 FP 15/15 margin 0.319, second site 0/10 8/8 margin 0.381)
    hailo_q    the quantised HAR in the DFC emulator (bit-level model of the chip's arithmetic)

Same frames, same five references, rule A3, inference_onnx.Model's confirm()/window_scores() -
imported from quant_eval.py, which already reproduced the device. Features are cached per backbone
and set under cnn_cache/, so a run that is stopped (background jobs die after ~30 min) resumes.

    python cnn_quant_eval.py --har wrn50_l3_quantized.har [--plumbing]
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quant_eval import EVAL, V3_SUPPORTS, judge, loo, scorer  # noqa: E402
from wrn_post import host_features  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
CACHE = "cnn_cache"


def load_sets(inputs):
    man = json.load(open(os.path.join(inputs, "manifest.json")))
    cfg = json.load(open(os.path.join(inputs, "pi_config.json")))
    sets = {}
    for it in man["items"]:
        if it.get("frame"):
            sets.setdefault(it["set"], []).append(it["frame"])

    def idx(fr):
        return os.path.splitext(os.path.basename(fr))[0].rsplit("_", 1)[-1]
    sets["v3_support"] = [next(f for f in sets["v3_support"] if idx(f) == i) for i in V3_SUPPORTS]
    needed = sorted({s for trio in EVAL.values() for s in trio})
    return cfg, {s: sets[s] for s in needed}


def normalised_nchw(rgb):
    return ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]


class Ort:
    name = "ort_fp32"

    def __init__(self):
        import onnxruntime as ort
        self.s = ort.InferenceSession("wrn50_l3.onnx", providers=["CPUExecutionProvider"])

    def raw(self, rgb):
        return self.s.run(None, {"image": normalised_nchw(rgb)})[0][0]          # [1024, 48, 48]


class Emu:
    def __init__(self, har, quantised):
        from hailo_sdk_client import ClientRunner, InferenceContext
        self.name = "hailo_q" if quantised else "hailo_native"
        self.r = ClientRunner(har=har)
        self.kind = InferenceContext.SDK_QUANTIZED if quantised else InferenceContext.SDK_NATIVE
        self.quantised = quantised

    def raw(self, rgb):
        # the quantised HAR carries the normalisation layer (raw 0-255 in); the parsed one does not
        x = rgb[None].astype(np.float32) if self.quantised else normalised_nchw(rgb).transpose(0, 2, 3, 1)
        with self.r.infer_context(self.kind) as ctx:
            out = self.r.infer(ctx, x)
        o = np.asarray(out[0] if isinstance(out, (list, tuple)) else out)
        return o.reshape(48, 48, 1024).transpose(2, 0, 1)                       # NHWC -> CHW


def features(be, frames, key):
    """cached per FRAME: the quantised emulator takes ~68 s per frame, so v3_normal alone (27 frames)
    outlasts a ~30-min background job - each frame must survive the job being stopped"""
    path = os.path.join(CACHE, f"{key}.npy")
    if os.path.exists(path):                                   # a whole set from an earlier run
        return list(np.load(path))
    out, t0, done = [], time.time(), 0
    for i, rgb in enumerate(frames):
        fp = os.path.join(CACHE, f"{key}__{i:03d}.npy")
        if os.path.exists(fp):
            out.append(np.load(fp))
            continue
        f = host_features(be.raw(rgb)).astype(np.float32)
        np.save(fp, f)
        out.append(f)
        done += 1
        print(f"  {key:<28} frame {i + 1}/{len(frames)}", flush=True)
    if done:
        print(f"  {key:<28} {len(frames)} frames, {(time.time() - t0) / done:.1f} s/frame", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="backbone_inputs")
    ap.add_argument("--har", default="wrn50_l3_quantized.har")
    ap.add_argument("--parsed", default="wrn50_l3_parsed.har")
    ap.add_argument("--plumbing", action="store_true", help="also check the parsed HAR natively on 2 frames")
    ap.add_argument("--only", choices=sorted(EVAL), help="evaluate one set trio only (early signal)")
    a = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)

    cfg, sets = load_sets(a.inputs)
    if a.only:
        for k in [k for k in EVAL if k != a.only]:
            del EVAL[k]
        sets = {s: v for s, v in sets.items() if s in EVAL[a.only]}
    frames = {s: [cv2.imread(os.path.join(a.inputs, f))[:, :, ::-1].copy() for f in sets[s]] for s in sets}
    pvs = {s: [np.load(os.path.join(a.inputs, f.replace(".png", "_pv.npy"))) for f in sets[s]] for s in sets}
    print("sets: " + ", ".join(f"{k} {len(v)}" for k, v in sorted(frames.items())), flush=True)

    feats = {}
    ref = Ort()
    feats["ort_fp32"] = {s: features(ref, frames[s], f"ort_fp32__{s}") for s in sets}
    if a.plumbing:
        nat = Emu(a.parsed, quantised=False)
        f = [host_features(nat.raw(rgb)) for rgb in frames["v3_normal"][:2]]
        c = np.concatenate([(x * y).sum(-1).ravel() for x, y in zip(f, feats["ort_fp32"]["v3_normal"][:2])])
        print(f"  plumbing: parsed HAR native vs onnxruntime, cosine min {c.min():.6f}", flush=True)
    q = Emu(a.har, quantised=True)
    feats["hailo_q"] = {s: features(q, frames[s], f"hailo_q__{s}") for s in sets}

    c = np.concatenate([(np.stack(feats["hailo_q"][s]) * np.stack(feats["ort_fp32"][s])).sum(-1).ravel() for s in sets])
    print(f"\nper-patch cosine, hailo_q vs ort_fp32: median {np.median(c):.5f}  5th pct "
          f"{np.percentile(c, 5):.5f}  min {c.min():.5f}")
    print("for scale: DINOv3 on the Hailo-8 0.4607; DINOv3 fp16 on a GPU 1.0000 (verdicts unchanged)")

    for tag, (sup, nor, dfc) in EVAL.items():
        print(f"\n{tag}: bank {sup} ({len(frames[sup])}), normals {len(frames[nor])}, defects {len(frames[dfc])}")
        print(f"  {'backbone':<10}{'thresholds':<26}{'FP':>7}{'recall':>8}{'inval':>7}"
              f"{'normal max':>12}{'defect min':>12}{'margin':>9}")
        for b in ("ort_fp32", "hailo_q"):
            m = scorer(cfg)
            S, V = np.stack(feats[b][sup]).astype(np.float32), np.stack(pvs[sup])
            m.thr = loo(m, S, V)
            m.S, m.SV, m.anchor_feat = S, V, S[0]
            rn = [judge(m, f, pv) for f, pv in zip(feats[b][nor], pvs[nor])]
            rd = [judge(m, f, pv) for f, pv in zip(feats[b][dfc], pvs[dfc])]
            fp, tp = sum(v == "NG" for v, _ in rn), sum(v == "NG" for v, _ in rd)
            inval = sum(v == "INVALID" for v, _ in rn + rd)
            nmax, dmin = np.nanmax([s for _, s in rn]), np.nanmin([s for _, s in rd])
            thr = " ".join(f"{m.thr[k]:.4f}" for k in m.modes)
            print(f"  {b:<10}{thr:<26}{f'{fp}/{len(rn)}':>7}{f'{tp}/{len(rd)}':>8}{inval:>7}"
                  f"{nmax:12.3f}{dmin:12.3f}{dmin - nmax:9.3f}", flush=True)


if __name__ == "__main__":
    main()
