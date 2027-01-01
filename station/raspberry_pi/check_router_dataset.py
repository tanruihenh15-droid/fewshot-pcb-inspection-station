#!/usr/bin/env python3
"""After a capture session: does the router still tell the two products apart?

Run this between capturing a new dataset and building an export from it. A fresh capture is a
new condition - new lamp warm-up, new seating, possibly a nudged fixture - and the router's
accuracy is known to track the capture round (R8 97.1 %, R6 80.4 %, R4 ~30 % on the Pi,
2026-12-13). Finding that out now costs ten seconds; finding it out on demo day costs the demo.

Which class a folder SHOULD come back as is taken from the workspace it lives in, which is the
rule the project already follows: the perfboard at the top of ~/yolo_project, the D1 R32 under
esp32/.

    cd ~/yolo_project
    python3 Raspi/check_router_dataset.py --config router.json

    # just the sessions captured today
    python3 Raspi/check_router_dataset.py --config router.json --only new

Folders that hold exports or banks rather than rig photos are skipped automatically: feeding
the router a 768x768 canonical template scores near zero and means nothing, because the model
was trained on whole rig photos. Anything with a pi_config.json or a template*.png in it is
left out, as is any _rejected folder - those photos were excluded on purpose.

Exit code is 0 only if every photo in every folder was routed to the right product.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from router import BoardRouter, load_config, CLASSES          # noqa: E402

IMG = (".jpg", ".jpeg", ".png")


MIN_LONG_SIDE = 1600        # a rig photo is 3280x2464; a canonical crop or heatmap is 768


def is_photo_dir(d):
    """A folder of RIG photos, not an export, a bank, or a pile of heatmap overlays.

    Decided on the image size rather than the folder name, which is the only rule that holds:
    templates, reference crops and heatmap overlays are all 768 px canonical images, and the
    router was trained on whole rig photos, so it scores near zero on any of them and the
    number means nothing. Names like heat_*, *_out and *_exp_* do not cover every case.
    """
    try:
        names = sorted(os.listdir(d))
    except OSError:
        return None, "unreadable"
    imgs = [n for n in names if n.lower().endswith(IMG)]
    if not imgs:
        return None, None                  # nothing here, not worth reporting
    if os.path.basename(d) == "_rejected":
        return None, "excluded on purpose when the set was captured"
    if any(n.lower() == "pi_config.json" for n in names):
        return None, "an export, not a capture"
    probe = cv2.imread(os.path.join(d, imgs[0]))
    if probe is None:
        return None, "first image unreadable"
    long_side = max(probe.shape[:2])
    if long_side < MIN_LONG_SIDE:
        return None, "%d px images - canonical crops or heatmaps, not rig photos" % long_side
    return True, None


def photo_dirs(root, depth=3):
    """Every folder of photos under root, root itself included."""
    out, skipped, base = [], [], os.path.abspath(root)
    if not os.path.isdir(base):
        return out, skipped
    for cur, subs, _ in os.walk(base):
        if cur.count(os.sep) - base.count(os.sep) > depth:
            subs[:] = []
            continue
        subs[:] = [x for x in subs if not x.startswith(".")]
        ok, why = is_photo_dir(cur)
        if ok:
            out.append(cur)
        elif why:
            skipped.append((cur, why))
    return sorted(out), skipped


def sweep(router, d, expect):
    rows = {"n": 0, "ok": 0, "wrong": 0, "none": 0, "unread": 0}
    confs, margins, worst = [], [], None
    for f in sorted(os.listdir(d)):
        if not f.lower().endswith(IMG):
            continue
        rows["n"] += 1
        bgr = cv2.imread(os.path.join(d, f))
        if bgr is None:
            rows["unread"] += 1
            continue
        got = router.identify(bgr)
        if got is None:
            rows["none"] += 1
            if worst is None:
                worst = (f, "no board found")
            continue
        confs.append(got["conf"])
        if got.get("margin") is not None:
            margins.append(got["margin"])
        if got["key"] == expect:
            rows["ok"] += 1
        else:
            rows["wrong"] += 1
            if worst is None or worst[1] != "no board found":
                worst = (f, "called %s at %.2f" % (got["key"], got["conf"]))
    rows["conf_min"] = min(confs) if confs else None
    rows["margin_min"] = min(margins) if margins else None
    rows["worst"] = worst
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="router.json")
    ap.add_argument("--board-root", default="dataset",
                    help="perfboard photos; every folder under it is checked as custom_board")
    ap.add_argument("--esp32-root", default="esp32/dataset",
                    help="D1 R32 photos; every folder under it is checked as d1_r32")
    ap.add_argument("--only", help="only folders whose name contains this, e.g. 'new'")
    ap.add_argument("--min-margin", type=float, default=0.15,
                    help="flag a folder whose closest call was nearer than this to the other "
                         "product (default %(default)s). Not a pass/fail - the verdict is the "
                         "class being right - but a thin margin is where a new condition shows "
                         "up first.")
    ap.add_argument("--show-skipped", action="store_true",
                    help="list the folders left out, and why")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()

    r = BoardRouter(load_config(a.config), threads=a.threads)
    print(f"router {os.path.basename(r.weights)} ({r.kind}) | conf {r.conf} | classes {CLASSES}\n")

    bd, bs = photo_dirs(a.board_root)
    ed, es = photo_dirs(a.esp32_root)
    jobs = [(d, "custom_board") for d in bd] + [(d, "d1_r32") for d in ed]
    skipped = bs + es
    if a.only:
        jobs = [(d, e) for d, e in jobs if a.only in os.path.basename(d)]
    if not jobs:
        sys.exit("no rig-photo folders found under %s or %s%s"
                 % (a.board_root, a.esp32_root,
                    " matching " + repr(a.only) if a.only else ""))

    print("%-44s %-13s %5s %5s %6s %5s %8s %8s" %
          ("folder", "expected", "n", "ok", "wrong", "none", "conf min", "margin"))
    print("-" * 104)
    bad, thin, tot, tot_ok = [], [], 0, 0
    for d, expect in jobs:
        s = sweep(r, d, expect)
        tot += s["n"]
        tot_ok += s["ok"]
        name = os.path.relpath(d).replace("\\", "/")
        print("%-44s %-13s %5d %5d %6d %5d %8s %8s%s" % (
            name[-44:], expect, s["n"], s["ok"], s["wrong"], s["none"],
            "-" if s["conf_min"] is None else "%.3f" % s["conf_min"],
            "-" if s["margin_min"] is None else "%.3f" % s["margin_min"],
            "   <-- " + s["worst"][1] if s["worst"] else ""))
        if s["wrong"] or s["none"] or s["unread"]:
            bad.append((name, s))
        elif s["margin_min"] is not None and s["margin_min"] < a.min_margin:
            thin.append((name, s["margin_min"]))

    print("-" * 104)
    print("%d photos in %d folders | %d routed correctly (%.1f %%)" %
          (tot, len(jobs), tot_ok, 100.0 * tot_ok / tot if tot else 0.0))
    if thin:
        print("\nthin margin (still correct, but close to the other product):")
        for n, m in thin:
            print("  %-50s %.3f" % (n, m))
    if skipped and a.show_skipped:
        print("\nskipped (not rig photos):")
        for d, why in skipped:
            print("  %-56s %s" % (os.path.relpath(d).replace("\\", "/")[-56:], why))
    elif skipped:
        print("%d folder(s) skipped as not rig photos; --show-skipped lists them" % len(skipped))
    if bad:
        print("\nNOT SAFE TO BUILD FROM YET:")
        for n, s in bad:
            print("  %-44s %d wrong, %d no board, %d unreadable%s" %
                  (n, s["wrong"], s["none"], s["unread"],
                   "  first: " + s["worst"][0] if s["worst"] else ""))
        print("\nLook at the named photos. The usual causes, in order: the board was seated the "
              "same way in every shot, the fixture or background moved since the router was "
              "trained, or the board is much nearer or further than before.")
        sys.exit(1)
    print("\nEvery photo routed to the right product. Safe to build exports from this capture.")


if __name__ == "__main__":
    main()
