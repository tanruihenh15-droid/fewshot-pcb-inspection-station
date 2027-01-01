"""Where the backbone time actually goes on the device.

Sweeps the ONNX Runtime thread count on the exported graph and reports the effective throughput, so the
question "is this compute bound on four cores or stuck on one" is answered by measurement rather than by
guessing. Every setting is timed from the same thermal state, because a Pi 5 under sustained load drops its
clock and a sweep taken while it heats up measures the cooling, not the processor.

    python3 Raspi/bench_backbone.py --export pi_export_v2
    python3 Raspi/bench_backbone.py --export pi_export_v2 --onnx dinov3_opt.onnx --threads 4
"""
import argparse
import json
import os
import time

import numpy as np
import onnxruntime as ort


def gflop(size, patch, dim=384, layers=12, extra=5):
    """one forward pass of a ViT, counted as 2 FLOP per multiply-accumulate"""
    n = (size // patch) ** 2 + extra
    per_layer = (n * dim * 3 * dim            # qkv
                 + 2 * n * n * dim            # the two attention matmuls
                 + n * dim * dim              # output projection
                 + 2 * n * dim * 4 * dim)     # mlp
    return 2 * layers * per_layer / 1e9


def temp():
    try:
        return float(os.popen("vcgencmd measure_temp").read().strip().split("=")[-1].rstrip("'C"))
    except Exception:                                     # noqa: BLE001 - a nicety, not a requirement
        return float("nan")


def capped():
    """is the clock being held down right now, which makes any timing taken now meaningless"""
    try:
        f = int(os.popen("vcgencmd get_throttled").read().strip().split("=")[-1], 16)
        return bool(f & 0x6)                              # bit 1 frequency capped, bit 2 throttled now
    except Exception:                                     # noqa: BLE001
        return False


def cool_to(limit, budget):
    """wait for the SoC to come back under `limit` so every setting starts from the same state"""
    t0 = time.time()
    while time.time() - t0 < budget:
        if not (temp() > limit or capped()):
            return True
        time.sleep(5)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="pi_export_v2")
    ap.add_argument("--onnx", help="override the graph named in pi_config.json")
    ap.add_argument("--threads", default="1,2,3,4", help="comma separated intra-op thread counts")
    ap.add_argument("--runs", type=int, default=3, help="timed passes per setting, the median is reported")
    ap.add_argument("--cool-to", type=float, default=60.0, help="wait for this SoC temperature before each setting")
    ap.add_argument("--cool-budget", type=float, default=300.0, help="seconds to wait for it before giving up")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.export, "pi_config.json")))
    name = args.onnx or cfg["onnx"]
    path = os.path.join(args.export, name)
    size, patch = int(cfg["image_size"]), int(cfg["patch_size"])
    dtype = np.float16 if cfg.get("precision") == "fp16" else np.float32
    work = gflop(size, patch)

    print(f"{name} | {size}px | {(size // patch) ** 2} patch tokens | {work:.0f} GFLOP per pass")
    print(f"cores {os.cpu_count()} | cooling to {args.cool_to:.0f} C before each setting")
    print(f"\n{'threads':>7}  {'median ms':>9}  {'GFLOP/s':>8}  {'vs 1':>6}  {'C start':>7}  {'C end':>6}  {'capped':>6}")

    x = np.random.rand(1, 3, size, size).astype(dtype)
    base, dirty = None, False
    for t in [int(v) for v in args.threads.split(",")]:
        reached = cool_to(args.cool_to, args.cool_budget)
        c0 = temp()
        o = ort.SessionOptions()
        o.intra_op_num_threads = t
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
        n = sess.get_inputs()[0].name
        sess.run(None, {n: x})                            # warm up, the first pass allocates the arenas
        ms = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            sess.run(None, {n: x})
            ms.append((time.perf_counter() - t0) * 1000)
        m = float(np.median(ms))
        cap = capped()
        base = base or m
        dirty = dirty or cap or not reached
        print(f"{t:>7}  {m:>9.0f}  {work / (m / 1000):>8.1f}  {base / m:>5.2f}x  {c0:>7.1f}  {temp():>6.1f}  "
              f"{'YES' if cap else 'no':>6}")
        del sess

    print()
    if dirty:
        print("at least one setting ran capped or never reached the target temperature, so this table measures")
        print("a thermally limited machine rather than the processor. Fix the cooling before reading it.")
    else:
        print("every setting started from the same thermal state, so the scaling column is the real parallelism")


if __name__ == "__main__":
    main()
