#!/usr/bin/env python3
"""indicator_test.py - check the traffic light and the OLED without the camera or the model.

    python indicator_test.py                 run every state on the real hardware, 3 s each
    python indicator_test.py --hold 5        5 s per state
    python indicator_test.py --png out_dir   only draw the OLED screens as PNGs (any machine)

Pins and the OLED driver come from indicator.DEFAULTS; --export reads the "indicator" block
of <export>/pi_config.json instead, so the test uses exactly what station.py will use.
"""
import argparse
import json
import os
import time

import indicator as ind

SAMPLES = [
    ("BOOT", {"verdict": None}),
    ("READY", {"verdict": None}),
    ("BUSY", {"verdict": None}),
    ("OK", {"verdict": "OK", "score": 0.6912, "ms": {"backbone": 900, "score": 300}}),
    ("BUSY", {"verdict": None}),
    ("NG", {"verdict": "NG", "score": 1.0641, "ms": {"backbone": 900, "score": 340}}),
    ("BUSY", {"verdict": None}),
    ("INVALID", {"verdict": "INVALID", "reason": "lighting", "ms": {}}),
    ("READY", {"verdict": None}),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hold", type=float, default=3.0, help="seconds per state")
    ap.add_argument("--png", help="write the screens as PNG files here and exit (no hardware)")
    ap.add_argument("--export", help="read the 'indicator' block from <export>/pi_config.json")
    ap.add_argument("--label", default="indicator test")
    args = ap.parse_args()

    cfg = {}
    if args.export:
        with open(os.path.join(args.export, "pi_config.json"), encoding="utf-8") as fh:
            cfg = json.load(fh).get("indicator", {})

    if args.png:
        os.makedirs(args.png, exist_ok=True)
        counts = {"OK": 12, "NG": 3, "INVALID": 1}
        for i, (state, res) in enumerate(SAMPLES):
            info = {"label": args.label, "number": 16, "score": res.get("score"),
                    "reason": res.get("reason"),
                    "seconds": sum(res.get("ms", {}).values()) / 1000 if res.get("ms") else None}
            img = ind.render(state, info, counts).convert("L").resize((512, 256), 0)
            out = os.path.join(args.png, f"{i}_{state.lower()}.png")
            img.save(out)
            print(out)
        return

    dev = ind.Indicator(True, cfg, label=args.label)
    if not dev.enabled:
        raise SystemExit("nothing to test - see the [indicator] lines above")
    try:
        for state, res in SAMPLES:
            print(f"-> {state}")
            if state == "BOOT":
                dev.boot()
            elif state == "READY":
                dev.ready()
            elif state == "BUSY":
                dev.busy()
            else:
                dev.result(res)
            time.sleep(args.hold)
    finally:
        dev.close()
    print("done - every LED should now be off and the screen blank")


if __name__ == "__main__":
    main()
