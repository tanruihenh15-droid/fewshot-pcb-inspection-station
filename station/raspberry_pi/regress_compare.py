#!/usr/bin/env python3
"""Regression check: does the current inference_onnx.py still give the old verdicts on the same photos?

Runs the current code on --dir with --export, then compares photo by photo with an OLD results CSV
written by an earlier version (same export, same photos).

    cd ~/yolo_project
    python Raspi/regress_compare.py --export pi_export_wrn_L5 --dir dataset/<set> --old <old_results.csv>

Prints every photo whose verdict changed and the largest score difference. Exit code 0 = identical
verdicts, 1 = at least one verdict changed.
"""
import argparse
import csv
import os
import subprocess
import sys


def load(p):
    return {r["file"]: r for r in csv.DictReader(open(p))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--old", required=True, help="results CSV from the earlier version")
    ap.add_argument("--new", default="regress_new.csv")
    ap.add_argument("--threads", default="4")
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run([sys.executable, os.path.join(here, "inference_onnx.py"), "--export", a.export,
                    "--dir", a.dir, "--threads", a.threads, "--csv", a.new], check=True)
    old, new = load(a.old), load(a.new)
    common = sorted(set(old) & set(new))
    if not common:
        sys.exit("no photo in common - is --old from the same folder?")
    changed, worst = [], (0.0, "")
    for f in common:
        o, n = old[f], new[f]
        if o.get("verdict") != n.get("verdict"):
            changed.append((f, o.get("verdict"), o.get("score"), n.get("verdict"), n.get("score")))
        try:
            d = abs(float(o["score"]) - float(n["score"]))
            if d > worst[0]:
                worst = (d, f)
        except (KeyError, ValueError):
            pass
    print(f"\n{len(common)} photos compared ({len(set(old) - set(new))} only in old, "
          f"{len(set(new) - set(old))} only in new)")
    print(f"largest score difference {worst[0]:.4f} ({worst[1]})")
    if changed:
        print(f"VERDICT CHANGED on {len(changed)}:")
        for f, ov, os_, nv, ns in changed:
            print(f"  {f}: old {ov} {os_} -> new {nv} {ns}")
        sys.exit(1)
    print("IDENTICAL verdicts")


if __name__ == "__main__":
    main()
