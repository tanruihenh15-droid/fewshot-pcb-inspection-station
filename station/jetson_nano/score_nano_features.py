#!/usr/bin/env python3
"""Score features from nano_features.py the way the Pi scores them, and write compare_days.py-style CSVs.

The bank is the five references of the export's pi_config.json (ref5_L3b), its thresholds come from
rule A3 (largest leave-one-out score per mode, as rebuild_bank.py), and every test frame goes through
Raspi/inference_onnx.Model's own confirm() and window_scores(), imported, not rewritten. Only the
features differ between runs, so a Nano run and its laptop fp32 control can be compared directly,
and the CSVs drop into compare_days_out/ for matched_fp.py, pair_mcnemar.py and cascade_days.py.

    python jetson_nano/score_nano_features.py --dump <registered dump> --config <export>/pi_config.json \\
        --features feat_wrn_nano --tag nano_wrn_fp16 --out-dir compare_days_out [--ref feat_wrn_ort]

--ref adds a per-frame check against another feature set of the same frames: patch cosine and the
verdicts that differ.
"""
import argparse
import csv
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Raspi"))
from inference_onnx import Model  # noqa: E402


def scorer(cfg):
    """Model without its __init__: only the state confirm() and window_scores() read"""
    m = Model.__new__(Model)
    sc = cfg["scoring"]
    m.cfg, m.grid, m.size = cfg, int(cfg["grid"]), int(cfg["image_size"])
    m.sc, m.modes = sc, list(sc["modes"])
    m.edge, m.topk = int(sc.get("edge_rings", 0)), int(sc["top_k"])
    m.tile, m.reg = int(sc.get("tile", 0)), cfg["registration"]
    m.scorer, m.gemm_tile = "einsum", int(sc.get("gemm_tile", 8))   # gemm gives the same maps
    # _reduce() gained map smoothing after this script was written, so Model.__new__ was
    # missing the attribute. Both lines are copied from Model.__init__ verbatim, which on a
    # config with neither key gives tiles=1 and smooth=0.0 - the scoring is unchanged.
    m.tiles = int(cfg.get("tiles", 1))
    m.smooth = float(sc.get("smooth_sigma", 0.0)) * m.tiles
    return m


def loo(m, S, V):
    per = {k: [] for k in m.modes}
    for i in range(len(S)):
        o = [j for j in range(len(S)) if j != i]
        m.S, m.SV = S[o], V[o]
        for k, (raw, _) in m.window_scores(S[i], V[i]).items():
            per[k].append(float(raw))
    return {k: max(v) for k, v in per.items()}


def judge(m, f, pv):
    _, ok = m.confirm(f, pv)
    if not ok:
        return "INVALID", None
    s = max(raw / max(m.thr[k], 1e-9) for k, (raw, _) in m.window_scores(f, pv).items())
    return ("NG" if s > 1.0 else "OK"), float(s)


def auroc(neg, pos):
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True, help="registered dump: manifest.json, frames' _pv.npy")
    ap.add_argument("--config", required=True, help="pi_config.json of the export whose scoring is used")
    ap.add_argument("--features", required=True)
    ap.add_argument("--tag", required=True, help="CSV prefix, e.g. nano_wrn_fp16")
    ap.add_argument("--out-dir", default="compare_days_out")
    ap.add_argument("--ref", help="another feature folder of the same frames, to compare with")
    a = ap.parse_args()

    cfg = json.load(open(a.config))
    man = json.load(open(os.path.join(a.dump, "manifest.json")))
    items = {it["file"]: it for it in man["items"] if it.get("frame")}
    timing = {}
    tp = os.path.join(a.features, "timing.csv")
    if os.path.exists(tp):
        timing = {r["file"]: r for r in csv.DictReader(open(tp))}

    def feat(folder, it):
        p = os.path.join(folder, it["frame"].replace(".png", "_f.npy"))
        return np.load(p).astype(np.float32) if os.path.exists(p) else None

    def pv(it):
        return np.load(os.path.join(a.dump, it["frame"].replace(".png", "_pv.npy")))

    supports = [os.path.basename(s) for s in cfg.get("supports") or cfg.get("references") or []]
    missing = [s for s in supports if s not in items or feat(a.features, items[s]) is None]
    if len(supports) < 2 or missing:
        sys.exit("bank incomplete: references %s, missing %s" % (supports, missing))
    m = scorer(cfg)
    S = np.stack([feat(a.features, items[s]) for s in supports])
    V = np.stack([pv(items[s]) for s in supports])
    m.thr = loo(m, S, V)
    m.S, m.SV, m.anchor_feat = S, V, S[0]
    print("bank %d references, A3 %s" % (len(S), {k: round(v, 4) for k, v in m.thr.items()}))

    test = [it for it in items.values() if re.fullmatch(r"D\d+_test_\w+", it["set"])]
    rows, skipped, cos, flips = {}, 0, [], 0
    if a.ref:
        mr = scorer(cfg)
        Sr = np.stack([feat(a.ref, items[s]) for s in supports])
        mr.thr = loo(mr, Sr, V)
        mr.S, mr.SV, mr.anchor_feat = Sr, V, Sr[0]
    for it in sorted(test, key=lambda x: (x["set"], x["file"])):
        f = feat(a.features, it)
        if f is None:
            skipped += 1
            continue
        p = pv(it)
        verdict, s = judge(m, f, p)
        day, kind = it["set"].split("_test_")
        t = timing.get(it["file"], {})
        rows.setdefault((day, kind), []).append(
            {"file": it["file"], "verdict": verdict, "score": "" if s is None else "%.5f" % s,
             "ms_backbone": t.get("ms_backbone", ""), "ms_total": ""})
        if a.ref:
            g = feat(a.ref, it)
            if g is not None:
                cos.append(float(np.median((f * g).sum(-1)[p])))
                flips += judge(mr, g, p)[0] != verdict

    os.makedirs(a.out_dir, exist_ok=True)
    for (day, kind), rs in rows.items():
        with open(os.path.join(a.out_dir, "%s_%s_%s.csv" % (a.tag, day, kind)), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)

    print("\n%-6s %8s %10s %6s" % ("day", "FP", "recall", "inval"))
    days = sorted({d for d, _ in rows}, key=lambda d: int(d[1:]))
    for d in days + ["ALL"]:
        sel = [r for (dd, k), rs in rows.items() if d in (dd, "ALL") for r in rs]
        nor = [r for (dd, k), rs in rows.items() if d in (dd, "ALL") and k == "normal" for r in rs]
        dfc = [r for (dd, k), rs in rows.items() if d in (dd, "ALL") and k != "normal" for r in rs]
        print("%-6s %8s %10s %6d" % (d, "%d/%d" % (sum(r["verdict"] == "NG" for r in nor), len(nor)),
                                     "%d/%d" % (sum(r["verdict"] == "NG" for r in dfc), len(dfc)),
                                     sum(r["verdict"] == "INVALID" for r in sel)))
    sn = [float(r["score"]) for (d, k), rs in rows.items() if k == "normal" for r in rs if r["score"]]
    sd = [float(r["score"]) for (d, k), rs in rows.items() if k != "normal" for r in rs if r["score"]]
    print("AUROC %.3f" % auroc(sn, sd))
    bb = [float(r["ms_backbone"]) for rs in rows.values() for r in rs if r["ms_backbone"]]
    if bb:
        print("backbone ms median %.0f (min %.0f, max %.0f)" % (np.median(bb), min(bb), max(bb)))
    if skipped:
        print("%d test frames have no feature file and were left out" % skipped)
    if a.ref:
        print("vs %s: median per-frame patch cosine %.5f (lowest frame %.5f), verdicts that differ %d of %d"
              % (a.ref, np.median(cos), min(cos), flips, len(cos)))
    print("CSVs %s/%s_D*_*.csv" % (a.out_dir, a.tag))


if __name__ == "__main__":
    main()
