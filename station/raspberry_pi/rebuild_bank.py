#!/usr/bin/env python3
"""Rebuild the reference bank and the thresholds ON THE DEVICE, with the model that will run.

    # correctness check: rebuild with the SAME model and compare against the shipped thresholds
    python3 Raspi/rebuild_bank.py --export pi_export_v3 --refs dataset/pipeline_test/support_5shot --check

    # build an export for a different precision
    python3 Raspi/rebuild_bank.py --export pi_export_v3 --refs dataset/pipeline_test/support_5shot \\
            --onnx dinov3_s16_768_int8_pt.onnx --out pi_export_int8

    # enrol a NEW product: let the 2026-09-17 rule pick positional or global from the photos
    python3 Raspi/rebuild_bank.py --export pi_export_v3 --refs enrol_work/refs \\
            --relist --new-template --gate --out pi_export_newproduct

Without --gate the export keeps the modes it inherited, which is right for a rebuild of the SAME
product and wrong for a different one. With --gate both banks are built - positional on the
registered frames, global on the frames as captured - the four conditions are evaluated, and the
decision plus its evidence is written into the new pi_config.json under "gate".

Why this exists: `support_grids.npy` holds the reference FEATURES. Scoring an int8 query against
an fp32 bank adds the fp32-to-int8 discrepancy as a floor under every patch distance, and because
a normal board's true distances are small while a defect's are large, the floor lifts the normals
further than the defects. Measured on 2026-10-01: normal max 0.888 -> 1.468, defect min 1.190 ->
1.437, margin +0.302 -> -0.031, every one of 27 normals turned NG. That is a precision mismatch,
not a verdict about int8. Rebuilding the bank with the deployed model puts the same quantisation
error on both sides, so the reference-to-reference distances rise too and carry the threshold with
them. The 2026-09-16 spec requires exactly this.

The alignment template is NOT rebuilt. template.png defines the coordinate frame and is pinned to
the original support 0; changing it would move every patch index.
"""
import argparse
import json
import os
import shutil
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference_onnx import (Model, list_images, PRESENCE_DEFAULTS, find_silk_rois, mode_radius,  # noqa: E402
                            presence_features, presence_distance)


def reference_files(cfg, refs_dir):
    """The config's own reference list when it has one, so a rebuild cannot silently pick other boards."""
    named = cfg.get("supports") or cfg.get("references")
    if named:
        out = []
        for n in named:
            p = os.path.join(refs_dir, os.path.basename(n))
            if not os.path.exists(p):
                raise BuildError(f"reference {os.path.basename(n)} named in pi_config.json is not in {refs_dir}")
            out.append(p)
        return out
    print("[note] pi_config.json names no references; taking every image in the folder")
    return list_images(refs_dir)


def extract(model, paths, presence_size=None):
    """features and patch-valid masks for the references, through the deployed frame and registration;
    with presence_size also each reference's near-native warp for the presence stage"""
    F, V, W = [], [], []
    for p in paths:
        import cv2
        bgr = cv2.imread(str(p))
        if bgr is None:
            raise BuildError(f"cannot read {p}")
        frame, _, found = model.canonical(bgr)
        if model.frame["mode"] == "box_only" and not found:
            raise BuildError(f"{os.path.basename(str(p))}: the detector found no board box (frame.mode box_only) - "
                     f"a reference without a box cannot be in the bank")
        warped, pv, st, why = model.register(frame)
        if why != "ok":
            raise BuildError(f"{os.path.basename(str(p))}: registration failed ({why}) - a reference that "
                     f"does not register cannot be in the bank")
        F.append(model.features(warped))
        V.append(pv)
        if presence_size:
            W.append(model.presence_warp(presence_size))
        print(f"  {os.path.basename(str(p)):<44} inliers {st.get('inliers', '?')}")
    return np.stack(F).astype(np.float32), np.stack(V), W


def build_presence(cfg_presence, warps, new_rois, groups=None):
    """presence stage from the references alone: outlines, per-component range, LOO threshold

    The threshold is the worst distance of a reference from the range of the OTHER references. With one
    photo per board (the 5-shot banks) that is a leave-one-BOARD-out, i.e. how far a board the bank has not
    seen can sit; two photos of one board in the bank would make it optimistic, so keep one per board.
    """
    p = {**PRESENCE_DEFAULTS, **{k: v for k, v in (cfg_presence or {}).items()
                                 if k in PRESENCE_DEFAULTS}}
    if new_rois or not (cfg_presence or {}).get("rois"):
        rois = find_silk_rois(warps[0], p)
    else:
        rois = cfg_presence["rois"]
    if not rois:
        raise BuildError("presence: no component outline found in the silkscreen - check presence.hue / sat_min / val_min")
    G = [cv2.cvtColor(w, cv2.COLOR_BGR2GRAY) for w in warps]
    Fs = np.stack([presence_features(g, rois, p) for g in G])

    def rng(M):
        lo, hi = M.min(0), M.max(0)
        span = np.maximum(hi - lo, p["span_floor"] * np.abs(M.mean(0)) + 1e-3)
        return lo, hi, span

    loo = []
    g = groups if groups is not None else list(range(len(Fs)))
    for i in range(len(Fs)):
        lo, hi, span = rng(Fs[[j for j in range(len(Fs)) if g[j] != g[i]]])
        loo.append(float(presence_distance(Fs[i], lo, hi, span).max()))
    lo, hi, span = rng(Fs)
    out = dict(p)
    out.update({"rois": rois, "lo": lo.tolist(), "hi": hi.tolist(), "span": span.tolist(),
                "threshold": max(loo), "loo": loo, "n_refs": len(Fs),
                "rule": ("threshold = max leave-one-out distance among the references (one photo per board)"
                         if groups is None else
                         "threshold = max leave-one-BOARD-out distance (all photos of a board left out together)")})
    return out


class BuildError(Exception):
    """A reference the build cannot accept, or a setting it cannot honour.

    Raised instead of sys.exit() so the build can run inside a host process - station.py runs it
    in a thread, where sys.exit() in a worker is both silent and useless. main() turns it back
    into the same exit message, so nothing about the command line changes.
    """


GATE_GAMMA = 1.25          # pre-registered 2026-09-17; do NOT retune after seeing results


def support_frames(model, paths):
    """canonical() on each reference - the frame registration is given, and the frame a GLOBAL
    export scores directly. Read once here so the gate does not decode every photo three times."""
    frames = []
    for p in paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            raise BuildError(f"cannot read {p}")
        frame, _, found = model.canonical(bgr)
        if model.frame["mode"] == "box_only" and not found:
            raise BuildError(f"{os.path.basename(str(p))}: the detector found no board box - no mode can use "
                     f"a reference whose board was not located")
        frames.append(frame)
    return frames


def template_registration(model, frames, names):
    """condition 1 and 3: does each reference register onto the template, and how far off is it"""
    reg, resid = [], []
    for fr, nm in zip(frames, names):
        warped, pv, st, why = model.register(fr)
        reg.append(why == "ok")
        if why == "ok":
            resid.append(float(st.get("resid_patches", 0.0)))
        print(f"  {nm:<44} {'ok' if why == 'ok' else why:<14} inliers {st.get('inliers', '-')}"
              f"  residual {st.get('resid_patches', float('nan')):.2f} patches")
    return reg, (max(resid) if resid else None)


def pairwise_registration(model, frames, names):
    """condition 2: every reference must also register onto every OTHER reference.

    Registering onto the template only shows each board agrees with the anchor. Two boards can both
    pass that and still disagree with each other - the anchor's keypoints are shared, the rest are
    not. Swapping the template keypoints for support i's and reusing register() means the pairwise
    test runs through exactly the same SIFT, RANSAC and plausibility code as deployment.
    """
    keep = (model.template, model.tkp, model.tdes)
    ok, total, fails = 0, 0, []
    try:
        for i, fr_i in enumerate(frames):
            kp, des = model.sift.detectAndCompute(cv2.cvtColor(fr_i, cv2.COLOR_BGR2GRAY), None)
            if des is None or len(kp) < int(model.reg["min_good"]):
                fails.append(f"{names[i]} has too few keypoints to be registered ONTO")
                total += len(frames) - 1
                continue
            model.template, model.tkp, model.tdes = fr_i, np.float32([q.pt for q in kp]), des
            for j, fr_j in enumerate(frames):
                if i == j:
                    continue
                total += 1
                why = model.register(fr_j)[3]
                if why == "ok":
                    ok += 1
                else:
                    fails.append(f"{names[j]} -> {names[i]}: {why}")
    finally:
        model.template, model.tkp, model.tdes = keep
    for f in fails[:6]:
        print("  pair FAILED  " + f)
    if len(fails) > 6:
        print(f"  ... and {len(fails) - 6} more")
    return ok, total


def gate_decision(reg, pairs_ok, pairs_total, residual, thr_R, thr_G, radii, gamma=GATE_GAMMA):
    """The 2026-09-17 automatic rule, as a pure function so it can be tested without a camera.

    A position mode R is used only if ALL of these hold:
      1. every support registered onto the template
      2. every ordered pairwise SIFT registration between supports succeeded
      3. the support residual is <= R        (a mode narrower than the error cannot see past it)
      4. thr_R <= gamma * thr_G              (the window is at least as consistent as global)
    Otherwise GLOBAL.

    Returns (modes, why) - `why` is the evidence to show the operator, never a claim that the
    choice was correct. It is not: the rule is known to pick position when position hurts
    (VisA-WRN -0.225, Arduino -0.083); its measured safety is only that it falls back when
    registration FAILS.
    """
    why = {"gamma": gamma, "supports_registered": reg, "pairs_ok": pairs_ok,
           "pairs_total": pairs_total, "residual": residual,
           "thr_global": thr_G, "thr_position": dict(thr_R), "per_mode": {}}
    all_reg = bool(reg) and all(reg)
    all_pairs = pairs_total > 0 and pairs_ok == pairs_total
    kept = []
    for R in sorted(radii):
        name = "R%d" % R
        c3 = residual is not None and residual <= R
        c4 = thr_G is not None and thr_G > 0 and thr_R.get(name) is not None              and thr_R[name] <= gamma * thr_G
        ok = all_reg and all_pairs and c3 and c4
        why["per_mode"][name] = {"registered": all_reg, "pairs": all_pairs,
                                 "residual_le_R": c3, "thr_ratio_ok": c4,
                                 "ratio": (thr_R[name] / thr_G) if (thr_G and thr_R.get(name)) else None,
                                 "used": ok}
        if ok:
            kept.append(name)
    why["decision"] = "position" if kept else "global"
    if not kept:
        why["fell_back_because"] = ("a support did not register" if not all_reg else
                                    "a pairwise support registration failed" if not all_pairs else
                                    "no window passed the residual and threshold-ratio tests")
    return (kept or None), why


def loo_thresholds(model, S, V, groups=None):
    """rule A3: the threshold is the largest leave-one-out score over the references, no margin"""
    keep_S, keep_V = model.S, model.SV
    per_mode = {m: [] for m in model.modes}
    try:
        for i in range(len(S)):
            others = [j for j in range(len(S)) if (j != i if groups is None else groups[j] != groups[i])]
            model.S, model.SV = S[others], V[others]
            for m, (raw, _) in model.window_scores(S[i], V[i]).items():
                per_mode[m].append(float(raw))
    finally:
        model.S, model.SV = keep_S, keep_V
    return {m: float(np.max(v)) for m, v in per_mode.items()}, per_mode


def run(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True, help="the export to read the config and template from")
    ap.add_argument("--refs", required=True, help="folder holding the reference photos")
    ap.add_argument("--onnx", help="build the bank with this graph instead of the config's")
    ap.add_argument("--out", help="write a new export here (omit with --check)")
    ap.add_argument("--check", action="store_true",
                    help="rebuild with the CURRENT model and compare against the shipped thresholds")
    ap.add_argument("--relist", action="store_true",
                    help="take every image in --refs instead of the filenames pi_config.json "
                         "names; needed after a re-capture, whose files carry new timestamps")
    ap.add_argument("--n-refs", type=int,
                    help="with --relist: how many photos --refs must hold (default: as many as the "
                         "export was built with). The thresholds are recomputed from the new bank "
                         "either way; the count is only a guard against stray files in the folder")
    ap.add_argument("--new-template", action="store_true",
                    help="a NEW PRODUCT: make template.png from the first reference photo (sorted by "
                         "name) instead of keeping the export's. Never use it for a re-capture of the "
                         "same product - the template pins the patch grid")
    ap.add_argument("--presence", action="store_true",
                    help="also build the component presence stage (outlines from the silkscreen of the first "
                         "reference, ranges and threshold from the references); kept automatically when the "
                         "export already has one")
    ap.add_argument("--boards-per-pass", type=int,
                    help="references hold several photos per board, taken in passes of this many boards "
                         "(sorted photo j = board j mod K); thresholds then use leave-one-BOARD-out, leaving "
                         "every photo of a board out together. Default: one photo per board, plain leave-one-out")
    ap.add_argument("--gate", action="store_true",
                    help="decide position-vs-global automatically from the references (the 2026-09-17 "
                         "rule) instead of keeping the export's modes. For enrolling a NEW product.")
    ap.add_argument("--router", help="router.json: take the board box from the two-class "
                                     "board2_yolo, the same detector a routed station injects "
                                     "at inference. Required for a product that will run under "
                                     "station.py --router.")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tile", type=int)
    a = ap.parse_args(argv)
    if not a.check and not a.out:
        ap.error("give --out, or --check to only verify")
    if a.new_template and (a.check or not a.relist):
        ap.error("--new-template is for a new product: use it with --relist and --out")

    model = Model(a.export, threads=a.threads, onnx=a.onnx, tile=a.tile)
    if a.router:
        # Every canonical() below - references, presence warps, the new template - then crops to
        # board2_yolo's box, the same box a routed station injects at inference.
        import router as _r
        _rt = _r.attach(model, _r.load_config(a.router), threads=a.threads)
        print(f"[router] boxes from {os.path.basename(_rt.weights)} ({_rt.kind})")
    cfg = json.loads(json.dumps(model.cfg))              # a copy to edit
    if a.relist:
        # The named list exists so a rebuild cannot silently swap boards. After a re-capture the
        # names are new by construction, so the guard has to be lifted deliberately, never by
        # default - and the new list is written back into the rebuilt config below.
        for k in ("supports", "references"):
            cfg.pop(k, None)
    paths = reference_files(cfg, a.refs)
    want = a.n_refs or len(model.S)
    if a.relist and len(paths) != want:
        raise BuildError(f"--relist found {len(paths)} images in {a.refs}, expected {want}"
                 + ("" if a.n_refs else f" (the export was built with {len(model.S)} references; "
                    f"pass --n-refs {len(paths)} if a different count is intended)")
                 + ". Remove stray photos from the folder.")
    print(f"export {a.export} | graph {a.onnx or cfg['onnx']} | {model.precision} | "
          f"{len(paths)} references | modes {model.modes}\n")

    if a.new_template:
        # The template is the rectified 768 x 768 frame of the anchor reference, exactly what
        # canonical() hands to registration, so every board of the new product - the other
        # references included - is aligned onto the anchor's own patch grid.
        import cv2
        anchor = paths[0]
        frame, _, found = model.canonical(cv2.imread(str(anchor)))
        if not found:
            msg = (f"{os.path.basename(str(anchor))}: the four board corners were not found. "
                   f"canonical() fell back to the whole photo resized to {model.size}.")
            if not a.gate:
                raise BuildError(msg + " Check the board stands out from the mat, or put a better photo "
                               "first in the folder (the first name in sorted order is the anchor).")
            print("[gate] " + msg + " That frame is still fine for GLOBAL matching, so the gate "
                  "decides rather than this guard.")
        model.template = frame
        kp, des = model.sift.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
        n_kp = 0 if kp is None else len(kp)
        if des is None or n_kp < 500:
            msg = (f"the new template has only {n_kp} SIFT keypoints - too little texture to "
                   f"register boards onto it")
            if not a.gate:
                raise BuildError(msg)
            # Under --gate this is the gate's own first condition arriving early. Registration
            # will fail on every reference, the gate will fall back to GLOBAL, and the export
            # will say so. Refusing here would hide exactly the case global matching is for.
            print(f"[gate] {msg}. Leaving the decision to the gate: expect every reference to "
                  f"fail registration and the product to fall back to GLOBAL matching.")
        model.tkp = np.float32([q.pt for q in kp]) if n_kp else np.zeros((0, 2), np.float32)
        model.tdes = des
        print(f"NEW TEMPLATE from {os.path.basename(str(anchor))}: {n_kp} SIFT keypoints\n")

    want_presence = a.presence or bool(model.presence)
    psize = int((cfg.get("presence") or {}).get("size", PRESENCE_DEFAULTS["size"])) if want_presence else None
    names = [os.path.basename(str(q)) for q in paths]
    gate_info = None
    if a.gate:
        if a.check:
            ap.error("--gate decides the modes, so there are no shipped thresholds to --check against")
        gname = "R%d" % (model.grid - 1)
        pmodes = [m for m in model.modes if mode_radius(m) < model.grid - 1] or ["R1", "R2", "R3"]
        t_gate = {}
        frames = support_frames(model, paths)

        # Both banks get built, because the two thresholds the rule compares are not measured on the
        # same images: thr_R on registered frames, thr_G on the frames as captured. Deciding first and
        # building one bank would mean guessing the quantity the decision is about.
        t0 = time.perf_counter()
        print("\nregistration onto the template")
        reg, residual = template_registration(model, frames, names)
        print("\npairwise registration between references")
        pairs_ok, pairs_total = pairwise_registration(model, frames, names)
        print("  %d/%d ordered pairs registered" % (pairs_ok, pairs_total))
        t_gate["registration_checks"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        Sg = np.stack([model.features(fr) for fr in frames]).astype(np.float32)
        Vg = np.ones((len(frames), model.grid, model.grid), bool)
        t_gate["global_bank"] = (time.perf_counter() - t0) * 1000
        keep_modes = model.modes
        try:
            model.modes = [gname]
            thr_G_all, per_G = loo_thresholds(model, Sg, Vg)
            thr_G = thr_G_all[gname]
        finally:
            model.modes = keep_modes
        print("\nglobal bank %s  threshold %.4f  (mode %s)" % (Sg.shape, thr_G, gname))

        thr_R, Sr, Vr, Wr, per_R = {}, None, None, [], {}
        if all(reg):
            t0 = time.perf_counter()
            # psize here, not on a second pass: extract() takes the presence warp from the
            # homography register() has just produced, so it is a warp, not another backbone run
            Sr, Vr, Wr = extract(model, paths, psize)
            t_gate["position_bank"] = (time.perf_counter() - t0) * 1000
            try:
                model.modes = pmodes
                thr_R, per_R = loo_thresholds(model, Sr, Vr)
            finally:
                model.modes = keep_modes
            print("position bank %s  thresholds %s" % (Sr.shape,
                  "  ".join("%s %.4f" % (m, thr_R[m]) for m in pmodes)))
        else:
            print("position bank SKIPPED - a reference did not register, so there is nothing to align to")

        chosen, why = gate_decision(reg, pairs_ok, pairs_total, residual, thr_R, thr_G,
                                    [mode_radius(m) for m in pmodes])
        gate_info = dict(why)
        gate_info["timing_ms"] = {k: round(v, 1) for k, v in t_gate.items()}
        gate_info["rule"] = ("2026-09-17 pre-registered: position only if every reference registers, "
                             "every pairwise registration succeeds, the residual fits the window, and "
                             "thr_R <= %.2f * thr_G; otherwise global" % GATE_GAMMA)
        gate_info["caveat"] = ("A pre-registered decision procedure, not a guarantee. What has been "
                               "measured is that it falls back to global when registration fails; it "
                               "has also been measured choosing position where position scored worse. "
                               "Confirm on held-out boards of this product.")
        print("\nGATE -> %s%s" % (why["decision"].upper(),
              ("  modes %s" % chosen) if chosen else ("  (%s)" % why["fell_back_because"])))
        for m in pmodes:
            d = why["per_mode"][m]
            print("  %s  registered %-5s pairs %-5s residual<=R %-5s thr_ratio %-5s %s"
                  % (m, d["registered"], d["pairs"], d["residual_le_R"], d["thr_ratio_ok"],
                     "" if d["ratio"] is None else "(%.2f)" % d["ratio"]))

        if chosen:
            model.modes, S, V, W = chosen, Sr, Vr, Wr
            thr, per = {m: thr_R[m] for m in chosen}, per_R
        else:
            model.modes, S, V = [gname], Sg, Vg
            # the real leave-one-out scores, not a placeholder: setup_checks records them, and an
            # empty list there would make loo_r1 below raise instead of reporting the evidence
            thr, per = {gname: thr_G}, per_G
            W = []
            if psize:
                print("[note] presence needs alignment and this product fell back to global - "
                      "the presence stage is left out of this export")
                psize, want_presence = None, False
        groups = None
    else:
        S, V, W = extract(model, paths, psize)
        print(f"\nbank {S.shape}, valid patches per reference "
              f"{[int(v.sum()) for v in V]} of {model.grid * model.grid}")

        groups = [j % a.boards_per_pass for j in range(len(paths))] if a.boards_per_pass else None
        if groups is not None:
            print(f"leave-one-BOARD-out: {a.boards_per_pass} boards, groups {groups}")
        thr, per = loo_thresholds(model, S, V, groups)
    print("\nleave-one-out scores per reference")
    for m in model.modes:
        print(f"  {m}: " + "  ".join(f"{x:.4f}" for x in per[m]) + f"   -> threshold {thr[m]:.4f}")

    if a.check:
        print("\ncheck against the shipped thresholds (same graph, so these must agree)")
        worst = 0.0
        for m in model.modes:
            old, new = model.thr[m], thr[m]
            rel = abs(new - old) / max(old, 1e-9)
            worst = max(worst, rel)
            print(f"  {m}: shipped {old:.4f}  rebuilt {new:.4f}  diff {new - old:+.4f} ({rel:.2%})")
        print("\n" + ("PASS - the rebuild reproduces the export" if worst < 0.02 else
                      "FAIL - the rebuild does NOT reproduce the export, do not trust it for "
                      "another precision until this is understood"))
        return

    os.makedirs(a.out, exist_ok=True)
    graph = a.onnx or cfg["onnx"]
    for f in ("template.png", "board_yolo.pt", "board_yolo.hef"):
        if f == "template.png" and a.new_template:
            import cv2
            cv2.imwrite(os.path.join(a.out, f), model.template)
            continue
        src, dst = os.path.join(a.export, f), os.path.join(a.out, f)
        if os.path.exists(src) and os.path.abspath(src) != os.path.abspath(dst):
            shutil.copy(src, dst)
    src_graph = os.path.join(a.export, graph)
    if os.path.abspath(src_graph) != os.path.abspath(os.path.join(a.out, graph)):
        shutil.copy(src_graph, os.path.join(a.out, graph))
    np.save(os.path.join(a.out, "support_grids.npy"), S)
    np.save(os.path.join(a.out, "support_valid.npy"), V)
    cfg["onnx"] = graph
    cfg["scoring"]["thresholds"] = {m: thr[m] for m in model.modes}
    if gate_info is not None:
        cfg["scoring"]["modes"] = list(model.modes)
        # A global export must NOT require alignment at inference: the gate sent it down this path
        # precisely because these boards do not align, and demanding it would turn every one of them
        # into INVALID. Position exports leave the key alone, so the SIFT gate stays in force.
        reg_cfg = dict(cfg.get("registration") or {})
        reg_cfg["required"] = (gate_info["decision"] == "position")
        cfg["registration"] = reg_cfg
        cfg["gate"] = gate_info
    cfg["supports"] = [os.path.basename(str(p)) for p in paths]
    cfg.pop("status", None)          # make_wrn_export.py marks its base folder as not inspectable
    cfg["created"] = time.strftime("%Y-%m-%d %H:%M")
    # r=1 is the window the notebook's duplicate-reference check used, so keep comparing like
    # with like; without it, fall back to the strongest evidence each reference is distinct
    loo_r1 = per.get("R1") or [max(per[m][i] for m in model.modes) for i in range(len(paths))]
    checks = dict(cfg.get("setup_checks") or {})
    # extract() exits if one does not - but the gate path tolerates failure by design, so under
    # --gate this has to report what actually happened instead of a constant
    checks["every_support_registers"] = (all(gate_info["supports_registered"])
                                         if gate_info is not None else True)
    checks["loo_scores"] = [float(x) for x in loo_r1]
    checks["loo_scores_note"] = "recomputed on the device by rebuild_bank.py"
    cfg["setup_checks"] = checks
    cfg["rebuilt_with"] = {"graph": graph, "precision": model.precision,
                           "rule": ("A3, threshold = max(leave-one-out), no margin" if groups is None else
                                    f"A3 leave-one-BOARD-out ({a.boards_per_pass} boards per pass), no margin"),
                           "at": time.strftime("%Y-%m-%d %H:%M"), "from": a.export,
                           "refs": a.refs,
                           "template_note": ("NEW template made from " + os.path.basename(str(paths[0]))
                                             + " for a new product" if a.new_template else
                                             "template.png is still the ORIGINAL export's "
                                             "anchor - the coordinate frame is pinned")}
    if a.new_template:
        cfg["anchor"] = os.path.basename(str(paths[0]))
    if want_presence:
        pr = build_presence(cfg.get("presence"), W, new_rois=a.new_template, groups=groups)
        cfg["presence"] = pr
        prev = W[0].copy()
        for i, (x, y, w, h) in enumerate(pr["rois"]):
            cv2.rectangle(prev, (x, y), (x + w, y + h), (0, 0, 255), 3)
            cv2.putText(prev, str(i), (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imwrite(os.path.join(a.out, "presence_rois.jpg"), cv2.resize(prev, (1536, 1536), interpolation=cv2.INTER_AREA))
        print(f"\npresence: {len(pr['rois'])} component outlines, leave-one-out distances "
              + " ".join(f"{x:.2f}" for x in pr["loo"]) + f" -> threshold {pr['threshold']:.3f}")
    with open(os.path.join(a.out, "pi_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"\nwritten {a.out}: " + ", ".join(sorted(os.listdir(a.out))))
    print("Now score the held-out sets with --export " + a.out)
    return a.out


def main():
    """The command line: a refusal is an exit message and a non-zero status, as it always was."""
    try:
        run()
    except BuildError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
