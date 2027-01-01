#!/usr/bin/env python3
"""Time the CPU stages of the Pi pipeline on the Jetson Nano: SIFT registration, the alignment check and the
position-window scoring. Together with nano_features.py (the GPU backbone) this gives the per-board total.

Nothing is rewritten. Raspi/inference_onnx.Model is imported and its own register(), confirm() and
window_scores() run, built with __new__ so that no detector, Hailo or ONNX session is needed. The inputs
are the Pi's own intermediate files, so every stage can also be checked against the Pi:
  register()        input  = the Pi's canonical frame (<stem>_canon.png from board_dump_canon)
                    checked = patch-valid mask vs the Pi's <stem>_pv.npy, warped image vs the Pi's <stem>.png
  confirm(), window_scores()
                    input  = the Nano GPU features (feat_<b>_nano/<set>/<stem>_f.npy) and the Pi's pv
                    checked = verdict vs the laptop scoring of the same features (score_nano_features.py CSVs)
The board detector and the colour-mask framing (Model.canonical) are NOT timed: they need the YOLO detector,
which is not ported to the Nano.

Run on the Nano from the folder that holds Raspi/ and jetson_nano/ (python3 = 3.6, numpy 1.13 is fine):
    python3 jetson_nano/nano_cpu_stages.py --dump dump_canon --config pi_configs/wrn.json \\
        --template template.png --features feat_wrn_nano --out cpu_wrn
--skip-register times only confirm() and window_scores() when this OpenCV has no SIFT.
"""
import argparse
import csv
import json
import os
import re
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# inference_onnx.py may sit next to this script (the Nano's ~/nano_eval) or in ../Raspi (the laptop project)
sys.path[:0] = [HERE, os.path.join(HERE, "..", "Raspi")]
from inference_onnx import Model  # noqa: E402

# numpy before 1.17 (the Nano's apt numpy is 1.13.3) has no default mode for np.pad, which the Pi's gemm
# scorer calls as np.pad(..., constant_values=-2.0). numpy 1.17+ defaults to "constant", so filling that
# default in here gives the same result without touching inference_onnx.py.
if not hasattr(np.pad, "_nano_default"):
    _pad = np.pad

    def _pad_constant(array, pad_width, mode="constant", **kw):
        return _pad(array, pad_width, mode, **kw)
    _pad_constant._nano_default = True
    np.pad = _pad_constant

WARMUP = 3


def make_sift(n):
    if hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create(nfeatures=n), "cv2.SIFT_create"
    if hasattr(cv2, "xfeatures2d") and hasattr(cv2.xfeatures2d, "SIFT_create"):
        return cv2.xfeatures2d.SIFT_create(nfeatures=n), "cv2.xfeatures2d.SIFT_create"
    return None, None


class ScaledSift(object):
    """SIFT on the image scaled by `scale`, keypoints mapped back to full-size pixels, and timed.

    register() only reads kp[i].pt and the descriptors, so new KeyPoints with the scaled-back position
    are enough. The template goes through the same object, so template and frame share one scale.
    scale 1.0 passes the image through unchanged (same keypoints as the plain SIFT)."""

    def __init__(self, sift, scale):
        self.sift, self.scale, self.ms = sift, float(scale), 0.0

    def detectAndCompute(self, gray, mask):
        t = time.perf_counter()
        if self.scale == 1.0:
            out = self.sift.detectAndCompute(gray, mask)
        else:
            small = cv2.resize(gray, (int(round(gray.shape[1] * self.scale)), int(round(gray.shape[0] * self.scale))),
                               interpolation=cv2.INTER_AREA)
            kp, des = self.sift.detectAndCompute(small, None)
            k = 1.0 / self.scale
            kp = [cv2.KeyPoint(p.pt[0] * k, p.pt[1] * k, p.size * k, p.angle, p.response, p.octave, p.class_id)
                  for p in (kp or [])]
            out = (kp, des)
        self.ms = (time.perf_counter() - t) * 1000
        return out


def build(cfg, args, template):
    """a Model with only the state register(), confirm() and window_scores() read"""
    m = Model.__new__(Model)
    sc = cfg["scoring"]
    m.cfg, m.grid, m.size, m.patch = cfg, int(cfg["grid"]), int(cfg["image_size"]), int(cfg["patch_size"])
    m.reg, m.sc, m.modes = cfg["registration"], sc, list(sc["modes"])
    m.edge, m.topk = int(sc.get("edge_rings", 0)), int(sc["top_k"])
    m.tile = int(sc.get("tile", 0))
    m.scorer = str(args.scorer or sc.get("scorer", "einsum")).lower()
    m.gemm_tile = int(sc.get("gemm_tile", 8))
    # attributes newer inference_onnx.py versions read (tiled frames, score smoothing); same defaults as Model.__init__
    m.tiles = int(cfg.get("tiles", 1))
    m.smooth = float(sc.get("smooth_sigma", 0.0)) * m.tiles
    m.sift = None
    if template is not None:
        nf = int(args.sift_nfeatures or m.reg["sift_nfeatures"])
        sift, how = make_sift(nf)
        m.sift = ScaledSift(sift, args.sift_scale)
        how += ", nfeatures %d, scale %g" % (nf, args.sift_scale)
        m.set_matcher(args.matcher or m.reg.get("matcher", "bf"))
        kp, des = m.sift.detectAndCompute(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), None)
        m.tkp = np.float32([p.pt for p in kp]) if kp else np.zeros((0, 2), np.float32)
        m.tdes = des
        print("SIFT from %s, template %d keypoints, matcher %s" % (how, len(m.tkp), m.matcher_kind))
    return m


def loo(m, S, V):
    """rule A3 thresholds, as rebuild_bank.py and score_nano_features.py"""
    per = {k: [] for k in m.modes}
    for i in range(len(S)):
        o = [j for j in range(len(S)) if j != i]
        m.S, m.SV = S[o], V[o]
        for k, (raw, _) in m.window_scores(S[i], V[i]).items():
            per[k].append(float(raw))
    return {k: max(v) for k, v in per.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True, help="manifest.json, <stem>_canon.png, <stem>_pv.npy, <stem>.png")
    ap.add_argument("--canon", help="folder holding the <stem>_canon.png files, if not inside --dump")
    ap.add_argument("--config", required=True, help="pi_config.json of the export")
    ap.add_argument("--template", help="template.png of the export (needed unless --skip-register)")
    ap.add_argument("--features", required=True, help="feat_<b>_nano from nano_features.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scorer", choices=["einsum", "gemm"], help="override the config's scorer")
    ap.add_argument("--threads", type=int, default=0, help="cv2.setNumThreads; 0 leaves OpenCV's default")
    ap.add_argument("--skip-register", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="first N test frames only (0 = all)")
    ap.add_argument("--matcher", choices=["bf", "flann"], help="override the config's SIFT matcher")
    ap.add_argument("--save-warped", help="write this run's registered frames (references and tests) with "
                    "their pv and a manifest, as a frames folder for nano_features.py and score_nano_features.py")
    ap.add_argument("--sift-nfeatures", type=int, default=0, help="override the config's sift_nfeatures (4000)")
    ap.add_argument("--sift-scale", type=float, default=1.0,
                    help="detect SIFT on the frame scaled by this, keypoints mapped back (1.0 = as deployed)")
    a = ap.parse_args()

    if a.threads:
        cv2.setNumThreads(a.threads)
    cfg = json.load(open(a.config))
    man = json.load(open(os.path.join(a.dump, "manifest.json")))
    items = {it["file"]: it for it in man["items"] if it.get("frame")}

    template = None
    if not a.skip_register:
        if make_sift(1)[0] is None:
            sys.exit("this OpenCV %s has no SIFT; install an OpenCV with SIFT or run with --skip-register"
                     % cv2.__version__)
        if not a.template:
            sys.exit("--template is needed for registration")
        template = cv2.imread(a.template)
        if template is None:
            sys.exit("cannot read %s" % a.template)
    m = build(cfg, a, template)

    def path(it, suffix):
        return os.path.join(a.dump, it["frame"].replace(".png", suffix))

    def feat(it):
        p = os.path.join(a.features, it["frame"].replace(".png", "_f.npy"))
        return np.load(p).astype(np.float32)

    supports = [os.path.basename(s) for s in cfg["supports"]]
    S = np.stack([feat(items[s]) for s in supports])
    V = np.stack([np.load(path(items[s], "_pv.npy")) for s in supports])
    m.thr = loo(m, S, V)
    m.S, m.SV, m.anchor_feat = S, V, S[0]
    print("bank %d references, A3 %s, scorer %s, OpenCV %s threads %d, numpy %s"
          % (len(S), {k: round(v, 4) for k, v in m.thr.items()}, m.scorer, cv2.__version__,
             cv2.getNumThreads(), np.__version__))

    test = sorted((it for it in items.values() if re.match(r"D\d+_test_\w+$", it["set"])),
                  key=lambda x: (x["set"], x["file"]))
    if a.limit:
        test = test[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    saved = []

    def save(it, warped, pv):
        d = os.path.join(a.save_warped, os.path.dirname(it["frame"]))
        if not os.path.isdir(d):
            os.makedirs(d)
        cv2.imwrite(os.path.join(a.save_warped, it["frame"]), warped)
        np.save(os.path.join(a.save_warped, it["frame"].replace(".png", "_pv.npy")), pv)
        saved.append(it)

    if a.save_warped:
        if a.skip_register:
            sys.exit("--save-warped needs registration")
        for s_ in supports:                    # the bank must come from the same matcher as the tests
            it = items[s_]
            warped, pv, st, why = m.register(cv2.imread(os.path.join(a.canon or a.dump, it["canon"])))
            if why != "ok":
                sys.exit("reference %s did not register with this matcher: %s" % (s_, why))
            save(it, warped, pv)
    rows = []
    for n, it in enumerate([test[0]] * WARMUP + test):
        warm = n < WARMUP
        pv_pi = np.load(path(it, "_pv.npy"))
        r = {"file": it["file"], "set": it["set"]}
        if not a.skip_register:
            canon = cv2.imread(os.path.join(a.canon or a.dump, it["canon"]))
            t0 = time.perf_counter()
            warped, pv, st, why = m.register(canon)
            r["ms_register"] = (time.perf_counter() - t0) * 1000
            r["ms_sift"] = m.sift.ms
            r["reg"], r["inliers"], r["kp"] = why, st.get("inliers", ""), st.get("kp", "")
            if why == "ok":
                pi = cv2.imread(path(it, ".png"))
                r["pv_same"] = int(np.array_equal(pv, pv_pi))
                dif = np.abs(warped.astype(np.int16) - pi.astype(np.int16))
                r["warp_maxdiff"], r["warp_meandiff"] = int(dif.max()), float(dif.mean())
                if a.save_warped and not warm:
                    save(it, warped, pv)
        f = feat(it)
        t0 = time.perf_counter()
        _, ok = m.confirm(f, pv_pi)
        r["ms_confirm"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        ws = m.window_scores(f, pv_pi)
        r["ms_score"] = (time.perf_counter() - t0) * 1000
        s = max(raw / max(m.thr[k], 1e-9) for k, (raw, _) in ws.items())
        r["verdict"] = "INVALID" if not ok else ("NG" if s > 1.0 else "OK")
        r["score"] = "%.5f" % s
        if warm:
            continue
        rows.append(r)
        if len(rows) % 50 == 0:
            print("%d/%d frames" % (len(rows), len(test)))
            sys.stdout.flush()

    keys = ["file", "set", "verdict", "score", "ms_register", "ms_sift", "reg", "kp", "inliers", "pv_same", "warp_maxdiff",
            "warp_meandiff",
            "ms_confirm", "ms_score"]
    with open(os.path.join(a.out, "cpu_stages.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("%.1f" % v if k.startswith("ms_") else "%.3f" % v if k == "warp_meandiff" else v)
                        for k, v in r.items()})
    if a.save_warped:
        man_out = dict(man, items=saved, matcher=m.matcher_kind, note="registered by nano_cpu_stages.py")
        json.dump(man_out, open(os.path.join(a.save_warped, "manifest.json"), "w"), indent=1)
        print("saved %d registered frames to %s" % (len(saved), a.save_warped))
    info = {"matcher": getattr(m, "matcher_kind", None), "sift_nfeatures": a.sift_nfeatures or None,
            "sift_scale": a.sift_scale, "config": a.config, "features": a.features, "scorer": m.scorer, "frames": len(rows),
            "opencv": cv2.__version__, "cv2_threads": cv2.getNumThreads(), "numpy": np.__version__,
            "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(info, open(os.path.join(a.out, "info.json"), "w"), indent=1)

    def med(k):
        v = [r[k] for r in rows if k in r]
        return "%.1f (p90 %.1f)" % (np.median(v), np.percentile(v, 90)) if v else "-"

    print("\nmedian ms over %d frames: register %s (SIFT detect %s)  confirm %s  score %s"
          % (len(rows), med("ms_register"), med("ms_sift"), med("ms_confirm"), med("ms_score")))
    if not a.skip_register:
        okr = [r for r in rows if r["reg"] == "ok"]
        print("registration ok %d/%d, pv identical to the Pi %d/%d, warped image max |diff| median %s max %s,"
              " mean |diff| median %.3f max %.3f"
              % (len(okr), len(rows), sum(r["pv_same"] for r in okr), len(okr),
                 np.median([r["warp_maxdiff"] for r in okr]) if okr else "-",
                 max([r["warp_maxdiff"] for r in okr]) if okr else "-",
                 np.median([r["warp_meandiff"] for r in okr]) if okr else 0,
                 max([r["warp_meandiff"] for r in okr]) if okr else 0))
    print("verdicts NG %d, OK %d, INVALID %d; written %s/cpu_stages.csv"
          % tuple([sum(r["verdict"] == v for r in rows) for v in ("NG", "OK", "INVALID")] + [a.out]))


if __name__ == "__main__":
    main()
