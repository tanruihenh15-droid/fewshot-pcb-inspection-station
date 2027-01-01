#!/usr/bin/env python3
"""Score boards without a break for a fixed time and check that the Pi keeps up (pre-registration H5).

Fresh_Capture_Preregistration.md section 5: one export, 2 threads, 60 minutes, temperature and
`vcgencmd get_throttled` logged every 30 s. The photos of the given folders are linked into one soak
folder, and inference_onnx.py runs over it pass after pass (one process per pass, as compare_days.py
does, so a pass of ~90 boards keeps the CPU busy for ~2 minutes between model loads).

Pass criteria, fixed in the pre-registration:
    no shutdown           the script reaches its summary (a power cut leaves soak_log.csv on disk
                          up to the last sample, which is the evidence)
    throttled 0x0         every sample, including the first; reboot first if it is already non-zero
    drift < 10%           median ms_total, last 10 minutes vs first 10 minutes
    median <= 1600 ms     median ms_total in the last 10 minutes

Each board is scored many times, so the summary also counts boards whose verdict changed between
passes (expected 0: the pipeline is deterministic).

    cd ~/yolo_project && source venv/bin/activate
    python Raspi/thermal_soak.py --export pi_export_wrn_L3b_bf --dirs dataset/D30_test_*
    python Raspi/thermal_soak.py --export pi_export_effb4_int8 --dirs dataset/D30_test_*
"""
import argparse
import csv
import os
import statistics
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_backbones import run  # noqa: E402

EXT = (".jpg", ".jpeg", ".png", ".bmp")


def temp_c():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return int(f.read()) / 1000
    except OSError:
        return None


def throttled():
    try:
        r = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=5)
        return r.stdout.strip().split("=")[-1] or None
    except (OSError, subprocess.SubprocessError):
        return None


def ext5v():
    """the Pi 5's 5 V input rail as the PMIC reads it (official 27 W supply idles at ~5.1 V)"""
    try:
        r = subprocess.run(["vcgencmd", "pmic_read_adc", "EXT5V_V"], capture_output=True, text=True, timeout=5)
        return float(r.stdout.strip().split("=")[-1].rstrip("V"))
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def logger(path, interval, t0, stop):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "temp_c", "throttled", "ext5v_v"])
        while not stop.is_set():
            w.writerow([f"{time.time() - t0:.0f}", temp_c(), throttled(), ext5v()])
            f.flush()
            os.fsync(f.fileno())                       # survive a power cut
            stop.wait(interval)


def link_photos(dirs, soak):
    os.makedirs(soak, exist_ok=True)
    n = 0
    for d in dirs:
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(EXT):
                dst = os.path.join(soak, f"{os.path.basename(os.path.normpath(d))}__{f}")
                if not os.path.lexists(dst):
                    os.symlink(os.path.abspath(os.path.join(d, f)), dst)
                n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True)
    ap.add_argument("--dirs", nargs="+", required=True, help="folders of photos, e.g. dataset/D30_test_*")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--interval", type=float, default=30, help="seconds between temperature samples")
    ap.add_argument("--window", type=float, default=10, help="minutes compared at the start and the end")
    ap.add_argument("--out-dir", help="default soak_<export>")
    a = ap.parse_args()

    tag = os.path.basename(os.path.normpath(a.export))
    out = a.out_dir or f"soak_{tag}"
    if os.path.exists(os.path.join(out, "soak_log.csv")):
        # an earlier run's log is evidence (e.g. of a shutdown); a soak is never resumed or overwritten
        sys.exit(f"{out}/soak_log.csv exists - rename that folder or pass a new --out-dir")
    os.makedirs(out, exist_ok=True)
    n = link_photos(a.dirs, os.path.join(out, "photos"))
    if not n:
        sys.exit("no photos in --dirs")
    print(f"{tag}: {n} photos, {a.threads} threads, {a.minutes:g} min, log in {out}/soak_log.csv", flush=True)

    t0 = time.time()
    stop = threading.Event()
    log_path = os.path.join(out, "soak_log.csv")
    th = threading.Thread(target=logger, args=(log_path, a.interval, t0, stop), daemon=True)
    th.start()

    rows, i = [], 0                                    # rows: (minutes at end of pass, pass, row)
    try:
        while time.time() - t0 < a.minutes * 60:
            i += 1
            got = run(a.export, os.path.join(out, "photos"), a.threads, os.path.join(out, f"pass_{i:03d}.csv"))
            m = (time.time() - t0) / 60
            rows += [(m, i, r) for r in got]
            print(f"pass {i} done at {m:.1f} min, SoC {temp_c()} C, throttled {throttled()}", flush=True)
    finally:
        stop.set()
        th.join(timeout=a.interval + 5)

    # --- summary
    with open(log_path, newline="") as f:
        log = list(csv.DictReader(f))
    flags = sorted({r["throttled"] for r in log if r["throttled"] not in ("0x0", "", "None")})
    temps = [float(r["temp_c"]) for r in log if r["temp_c"] not in ("", "None")]
    volts = [float(r["ext5v_v"]) for r in log if r["ext5v_v"] not in ("", "None")]
    total = (time.time() - t0) / 60

    def med(lo, hi):
        v = [float(r["ms_total"]) for m, _, r in rows if lo <= m <= hi and r.get("score") and r.get("ms_total")]
        return statistics.median(v) if v else None

    first, last = med(0, a.window), med(total - a.window, total)
    # a pass ends after its boards, so the first window holds whole passes that ENDED in it
    drift = (last / first - 1) if first and last else None

    verdicts = {}
    for _, _, r in rows:
        verdicts.setdefault(r["file"], set()).add(r["verdict"])
    flips = sorted(f for f, v in verdicts.items() if len(v) > 1)

    print("\n" + "=" * 60)
    print(f"{tag}: {i} passes, {len(rows)} boards scored in {total:.1f} min")
    print(f"SoC temperature: start {temps[0] if temps else '-'} C, peak {max(temps) if temps else '-'} C, "
          f"end {temps[-1] if temps else '-'} C")
    if volts:
        print(f"5 V rail: min {min(volts):.3f} V, median {statistics.median(volts):.3f} V (samples, not transients)")
    if first is None or last is None:
        print(f"median ms_total: first {first}, last {last} - a window holds no finished pass, "
              f"run longer than 2 x --window")
    else:
        print(f"median ms_total: first {a.window:g} min {first:.0f}, last {a.window:g} min {last:.0f}")
    print(f"boards whose verdict changed between passes: {len(flips)}" + (f" {flips[:5]}" if flips else ""))
    print("-" * 60)
    checks = [
        ("no shutdown (summary reached)", True),
        ("throttled 0x0 in every sample" + (f" (saw {', '.join(flags)})" if flags else ""),
         not flags and any(r["throttled"] == "0x0" for r in log)),
        (f"drift < 10%" + (f" ({drift:+.1%})" if drift is not None else ""),
         drift is not None and abs(drift) < 0.10),
        (f"median <= 1600 ms in the last {a.window:g} min" + (f" ({last:.0f})" if last else ""),
         last is not None and last <= 1600),
    ]
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"H5 {'PASSES' if all(ok for _, ok in checks) else 'FAILS'}")


if __name__ == "__main__":
    main()
