#!/usr/bin/env python3
"""check_gemm.py - prove the GEMM window scorer equals the validated einsum scorer, and time both, on real boards.

For every photo the frame, registration and backbone run ONCE; then the window scoring runs with einsum
(the validated version) and with gemm at several block sizes. Reported per setting: the largest difference of
the distance maps and of the raw scores, how many verdicts changed, and the median scoring time.

    python Raspi/check_gemm.py --export pi_export_wrn_L3b --dir dataset/D1_test_normal --dir dataset/D1_test_hair
    python Raspi/check_gemm.py --export pi_export_wrn_L3b --dir dataset/D1_test_normal --write   # switch the config

--write changes the export's pi_config.json to scorer "gemm" with the fastest block size, ONLY if every verdict
matched and every score agreed within 1e-4; the old config is kept as pi_config.before_gemm.json. Without
--write nothing is changed. To go back: copy pi_config.before_gemm.json over pi_config.json, or run any
command with --scorer einsum.
"""
import argparse
import json
import os
import shutil
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference_onnx import Model, list_images  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True)
    ap.add_argument("--dir", action="append", required=True, help="a folder of photos, repeat for more")
    ap.add_argument("--tiles", type=int, nargs="+", default=[4, 6, 8, 12, 0], help="gemm block sizes to try")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max", type=int, default=0, help="at most this many photos per folder, 0 = all")
    ap.add_argument("--write", action="store_true", help="switch the config to gemm if everything agreed")
    a = ap.parse_args()

    m = Model(a.export, threads=a.threads)
    radii = [int(x[1]) for x in m.modes]
    print(f"export {a.export} | einsum tile {m.tile or 'off'} | gemm tiles {a.tiles} | modes {m.modes}")

    paths = []
    for d in a.dir:
        p = list_images(d)
        paths += p[:a.max] if a.max else p
    settings = [("einsum", None)] + [("gemm", t) for t in a.tiles]
    times = {s: [] for s in settings}
    worst_map = {s: 0.0 for s in settings}
    worst_score = {s: 0.0 for s in settings}
    flips = {s: 0 for s in settings}
    n = 0
    for p in paths:
        import cv2
        bgr = cv2.imread(p)
        if bgr is None:
            continue
        frame, _, _ = m.canonical(bgr)
        warped, pv, _, why = m.register(frame)
        if why != "ok":
            print(f"  skipped {os.path.basename(p)}: {why}")
            continue
        f = m.features(warped)
        n += 1
        ref_maps, ref_verdict, ref_raw = None, None, None
        for s in settings:
            m.scorer = s[0]
            if s[1] is not None:
                m.gemm_tile = s[1]
            t0 = time.perf_counter()
            best = m._best_maps(f, radii)
            ws = {mo: m._reduce(best[int(mo[1])], pv) for mo in m.modes}
            times[s].append((time.perf_counter() - t0) * 1000)
            raw = {mo: ws[mo][0] for mo in m.modes}
            fused = max(raw[mo] / max(m.thr[mo], 1e-9) for mo in m.modes)
            if ref_maps is None:
                ref_maps, ref_raw, ref_verdict = best, raw, fused > 1.0
                continue
            worst_map[s] = max(worst_map[s], max(float(np.abs(best[R] - ref_maps[R]).max()) for R in radii))
            worst_score[s] = max(worst_score[s], max(abs(raw[mo] - ref_raw[mo]) for mo in m.modes))
            flips[s] += (fused > 1.0) != ref_verdict
    if not n:
        sys.exit("no photo registered")

    print(f"\n{n} boards\n{'scorer':<14} {'median ms':>10} {'max map diff':>14} {'max score diff':>15} {'verdicts changed':>17}")
    for s in settings:
        name = "einsum" if s[1] is None else f"gemm tile {s[1] or 'off'}"
        print(f"{name:<14} {statistics.median(times[s]):>10.0f} {worst_map[s]:>14.2e} {worst_score[s]:>15.2e} {flips[s]:>17d}")

    gem = [s for s in settings if s[0] == "gemm"]
    ok = [s for s in gem if flips[s] == 0 and worst_score[s] < 1e-4]
    if not ok:
        print("\nno gemm setting agreed with einsum - keep the einsum scorer")
        return
    win = min(ok, key=lambda s: statistics.median(times[s]))
    e_ms, g_ms = statistics.median(times[settings[0]]), statistics.median(times[win])
    print(f"\nfastest agreeing setting: gemm tile {win[1]}  ({g_ms:.0f} ms vs einsum {e_ms:.0f} ms, "
          f"{e_ms - g_ms:.0f} ms saved per board)")
    if a.write:
        cfgp = os.path.join(a.export, "pi_config.json")
        bak = os.path.join(a.export, "pi_config.before_gemm.json")
        if not os.path.exists(bak):
            shutil.copy(cfgp, bak)
        cfg = json.load(open(cfgp))
        cfg["scoring"]["scorer"], cfg["scoring"]["gemm_tile"] = "gemm", int(win[1])
        json.dump(cfg, open(cfgp, "w"), indent=2)
        print(f"written: {cfgp} now uses scorer gemm, tile {win[1]} (old config in {bak})")
    else:
        print("nothing changed (add --write to switch the config)")


if __name__ == "__main__":
    main()
