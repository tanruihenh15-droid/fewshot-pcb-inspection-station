#!/usr/bin/env python3
"""Step 5 of the "push the Nano" test: the whole DINOv3 board check in one process, photo to verdict,
either one board at a time (--mode sequential, the latency) or as a two-stage pipeline (--mode pipeline,
the throughput), so the per-stage sums of steps 1 to 3 are checked against a real run.

    stage A, CPU thread   read the photo, YOLO (TensorRT), canonical frame (corner search at --mask-scale),
                          SIFT registration onto the template (full size, BF)
    stage B, GPU thread   DINOv3 (two TensorRT engines), the host tail (LayerNorm, L2), the GPU scorer of
                          gpu_scorer.py, the confirm medians and the top-K on the host

In pipeline mode A works on board n + 1 while B works on board n; a queue of 2 frames sits between them.
All the code is the code of the earlier steps, imported: nano_front_stages (detector, canonical),
nano_cpu_stages (registration, Model), nano_features (backbone), gpu_scorer (scoring).

The five references go through the same path first (sequentially), then the A3 thresholds are computed
on the CPU and the bank goes to the GPU, so the run is self-contained. Verdicts can be compared with
score_dino_ms025 (the step 1 run that scored the same chain stage by stage) with --ref.

On the Nano from ~/nano_eval, after sudo jetson_clocks:
    OPENBLAS_CORETYPE=ARMV8 PYTHONPATH=~/nano_eval/sift_env python3 nano_pipeline.py --mode pipeline \\
        --dump nano_frames --raw nano_raw --config dino.json --template template.png \\
        --yolo board_yolo_fp16.engine --dino /home/pi/dino_b0_5w.engine /home/pi/dino_b1_11_5w.engine \\
        --norms dinov3_norms.npz --scorer-engine gpu_score_768.engine --mask-scale 0.25 --out pipe_dino
"""
import argparse
import csv
import json
import os
import re
import sys
import threading
import time

try:
    import queue
except ImportError:                    # pragma: no cover
    import Queue as queue

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "Raspi")]
import gpu_scorer as GS                 # noqa: E402
import nano_cpu_stages as NC            # noqa: E402
import nano_features as NF              # noqa: E402
import nano_front_stages as NFS         # noqa: E402

STOP = object()


class Args(object):
    scorer, matcher, sift_nfeatures, sift_scale = "gemm", "bf", 0, 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["sequential", "pipeline", "pipeline3"], required=True,
                    help="pipeline3: the GPU thread also runs YOLO (for the next photo, between two DINOv3 runs), "
                         "so the CPU thread never waits for the GPU; a third thread only reads photos")
    ap.add_argument("--dump", required=True, help="nano_frames: manifest.json (sets, file names)")
    ap.add_argument("--raw", required=True, help="the original photos")
    ap.add_argument("--config", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--yolo", required=True)
    ap.add_argument("--dino", nargs=2, required=True)
    ap.add_argument("--norms", required=True)
    ap.add_argument("--scorer-engine", required=True)
    ap.add_argument("--mask-scale", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", help="a cpu_stages.csv folder to compare verdicts with (e.g. score_dino_ms025)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    cfg = json.load(open(a.config))
    reg = cfg["registration"]
    sh = max(1, int(round(float(reg["contrast_shift_frac"]) * GS.G)))
    man = json.load(open(os.path.join(a.dump, "manifest.json")))
    items = {it["file"]: it for it in man["items"] if it.get("canon")}
    index = {}
    for root, _, files in os.walk(a.raw):
        for f in files:
            index.setdefault(f, os.path.join(root, f))

    # stage A objects
    det = NFS.TrtBoardDetector(a.yolo)
    front = NFS.build(cfg, det, a.mask_scale)
    m = NC.build(cfg, Args(), cv2.imread(a.template))
    # stage B objects
    bb = NF.TrtBackbone("dinov3", a.dino, NF.load_norms(a.norms))
    norms = bb.norms

    def stage_a(it):
        t = {}
        t0 = time.perf_counter()
        bgr = cv2.imread(index[it["file"]])
        t1 = time.perf_counter()
        canon, frac, corners = front.canonical(bgr)
        t2 = time.perf_counter()
        warped, pv, st, why = m.register(canon)
        t3 = time.perf_counter()
        t.update(read=(t1 - t0) * 1e3, front=(t2 - t1) * 1e3, register=(t3 - t2) * 1e3, a=(t3 - t0) * 1e3)
        return {"it": it, "warped": warped, "pv": pv, "why": why, "t": t, "t_start": t0}

    def features(warped):
        out = bb.raw(NF.model_input(warped, "dinov3"))
        return NF.post("dinov3", out, norms)

    # references, one at a time, then the bank
    supports = [os.path.basename(s) for s in cfg["supports"]]
    S, V = [], []
    for s in supports:
        r = stage_a(items[s])
        if r["why"] != "ok":
            sys.exit("reference %s: %s" % (s, r["why"]))
        S.append(features(r["warped"]))
        V.append(r["pv"])
    S, V = np.stack(S), np.stack(V)
    m.thr = NC.loo(m, S, V)
    m.S, m.SV, m.anchor_feat = S, V, S[0]
    scorer = GS.TrtRunner(a.scorer_engine, GS.bank_inputs(S, V, S[0], sh))
    print("bank ready: A3 %s, mode %s, mask scale %g" % ({k: round(v, 4) for k, v in m.thr.items()}, a.mode,
                                                        a.mask_scale))
    sys.stdout.flush()

    def stage_b(r):
        t = r["t"]
        t0 = time.perf_counter()
        if r["why"] != "ok":
            verdict, score = "INVALID", float("nan")
        else:
            f = features(r["warped"])
            t1 = time.perf_counter()
            best, selfs, anchors = scorer.run(f)
            contrast, ok = GS.confirm_from_maps(selfs, anchors, r["pv"], reg, sh)
            maps = GS.best_maps(best)
            ws = {md: m._reduce(maps[int(md[1])], r["pv"]) for md in m.modes}
            score = max(raw / max(m.thr[k], 1e-9) for k, (raw, _) in ws.items())
            verdict = "INVALID" if not ok else ("NG" if score > 1.0 else "OK")
            t.update(backbone=(t1 - t0) * 1e3, score=(time.perf_counter() - t1) * 1e3)
        t2 = time.perf_counter()
        t["b"] = (t2 - t0) * 1e3
        t["latency"] = (t2 - r["t_start"]) * 1e3
        it = r["it"]
        row = {"file": it["file"], "set": it["set"], "verdict": verdict, "score": "%.5f" % score, "reg": r["why"],
               "t_done": t2}
        row.update({"ms_" + k: "%.1f" % v for k, v in t.items()})
        return row

    test = sorted((it for it in items.values() if re.match(r"D\d+_test_\w+$", it["set"])),
                  key=lambda x: (x["set"], x["file"]))
    if a.limit:
        test = test[:a.limit]
    warm = [test[0]] * 3
    for it in warm:                                   # warm-up, not recorded
        stage_b(stage_a(it))

    rows = []
    t_run = time.perf_counter()
    if a.mode == "sequential":
        for it in test:
            rows.append(stage_b(stage_a(it)))
            if len(rows) % 50 == 0:
                print("%d/%d" % (len(rows), len(test)))
                sys.stdout.flush()
    elif a.mode == "pipeline3":
        # In "pipeline" the CPU thread's YOLO call waited behind a whole DINOv3 run on the GPU (front 260 ->
        # 1538 ms). Here all GPU work sits in one thread: YOLO for photo n + 1, then DINOv3 for board n.
        # The CPU thread gets the box and does the rest of the framing and the registration meanwhile.
        class BoxStub(object):
            box = None

            def detect(self, bgr, conf=0.25):
                return self.box
        stub = BoxStub()
        front_cpu = NFS.build(cfg, stub, a.mask_scale)
        conf = float(cfg["frame"]["yolo_conf"])
        q_raw, q_box, q_reg = queue.Queue(maxsize=2), queue.Queue(maxsize=2), queue.Queue(maxsize=2)
        err = []

        def reader():
            try:
                for it in test:
                    t0 = time.perf_counter()
                    bgr = cv2.imread(index[it["file"]])
                    q_raw.put((it, bgr, t0, (time.perf_counter() - t0) * 1e3))
            except Exception as e:
                err.append(e)
            q_raw.put(STOP)

        def framer():
            try:
                while True:
                    x = q_box.get()
                    if x is STOP:
                        break
                    it, bgr, t_start, t_read, box, t_det = x
                    t1 = time.perf_counter()
                    stub.box = box
                    canon, frac, corners = front_cpu.canonical(bgr)
                    t2 = time.perf_counter()
                    warped, pv, st, why = m.register(canon)
                    t3 = time.perf_counter()
                    q_reg.put({"it": it, "warped": warped, "pv": pv, "why": why, "t_start": t_start,
                               "t": {"read": t_read, "detect": t_det, "front": (t2 - t1) * 1e3,
                                     "register": (t3 - t2) * 1e3, "a": t_read + t_det + (t3 - t1) * 1e3}})
            except Exception as e:
                err.append(e)
            q_reg.put(STOP)

        def yolo_next():
            """YOLO on the next photo, handed to the CPU thread; False when the photos are done"""
            x = q_raw.get()
            if x is STOP:
                q_box.put(STOP)
                return False
            it, bgr, t_start, t_read = x
            t0 = time.perf_counter()
            box = det.detect(bgr, conf)
            q_box.put((it, bgr, t_start, t_read, box, (time.perf_counter() - t0) * 1e3))
            return True

        ths = [threading.Thread(target=reader), threading.Thread(target=framer)]
        for th in ths:
            th.start()
        more = yolo_next()
        while True:
            if more:
                more = yolo_next()                  # photo n + 1 on the GPU before board n's DINOv3
            r = q_reg.get()
            if r is STOP:
                break
            rows.append(stage_b(r))
            if len(rows) % 50 == 0:
                print("%d/%d" % (len(rows), len(test)))
                sys.stdout.flush()
        for th in ths:
            th.join()
        if err:
            raise err[0]
    else:
        q = queue.Queue(maxsize=2)
        err = []

        def producer():
            try:
                for it in test:
                    q.put(stage_a(it))
            except Exception as e:                   # surface errors of the CPU thread
                err.append(e)
            q.put(STOP)
        th = threading.Thread(target=producer)
        th.start()
        while True:
            r = q.get()
            if r is STOP:
                break
            rows.append(stage_b(r))
            if len(rows) % 50 == 0:
                print("%d/%d" % (len(rows), len(test)))
                sys.stdout.flush()
        th.join()
        if err:
            raise err[0]
    wall = time.perf_counter() - t_run

    os.makedirs(a.out, exist_ok=True)
    gaps = np.diff([r["t_done"] for r in rows]) * 1e3
    keys = ["file", "set", "verdict", "score", "reg", "ms_read", "ms_detect", "ms_front", "ms_register", "ms_a", "ms_backbone",
            "ms_score", "ms_b", "ms_latency"]
    with open(os.path.join(a.out, "cpu_stages.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    def med(k):
        v = [float(r[k]) for r in rows if k in r]
        return float(np.median(v)) if v else float("nan")
    print("mode %s, %d boards in %.1f s: one verdict every %.0f ms (median gap %.0f ms, p90 %.0f)"
          % (a.mode, len(rows), wall, wall * 1e3 / len(rows), np.median(gaps), np.percentile(gaps, 90)))
    print("median ms: A = read %.0f + front %.0f + register %.0f = %.0f | B = backbone %.0f + score %.0f = %.0f | "
          "latency %.0f" % (med("ms_read"), med("ms_front"), med("ms_register"), med("ms_a"), med("ms_backbone"),
                            med("ms_score"), med("ms_b"), med("ms_latency")))
    print("verdicts NG %d, OK %d, INVALID %d; registration ok %d/%d"
          % (sum(r["verdict"] == "NG" for r in rows), sum(r["verdict"] == "OK" for r in rows),
             sum(r["verdict"] == "INVALID" for r in rows), sum(r["reg"] == "ok" for r in rows), len(rows)))
    if a.ref:
        ref = {r["file"]: r for r in csv.DictReader(open(os.path.join(a.ref, "cpu_stages.csv")))}
        d = [r for r in rows if r["file"] in ref and ref[r["file"]]["verdict"] != r["verdict"]]
        print("verdicts different from %s: %d/%d %s" % (a.ref, len(d), len(rows),
                                                         ", ".join(r["set"] + " " + r["verdict"] for r in d[:10])))
    json.dump({"mode": a.mode, "mask_scale": a.mask_scale, "boards": len(rows), "wall_s": wall,
               "made": time.strftime("%Y-%m-%d %H:%M:%S")}, open(os.path.join(a.out, "info.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
