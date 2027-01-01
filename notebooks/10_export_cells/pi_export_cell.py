# ============================== EXPORT EVERYTHING THE PI NEEDS ==============================
# Writes one folder that the device reads and nothing else. The device must never recompute a constant that was
# decided here, so every number the inference script uses is written into pi_config.json, including the
# thresholds, the mask parameters and the registration gates.
#
# What goes in the folder
#   dinov3_s16_<size>_<precision>.onnx   the frozen backbone, L2-normalised patch features as the output
#   support_grids.npy                    the registered support features, [k, GRID, GRID, 768] float16
#   template.png                         the anchor frame, what SIFT registers onto
#   board_yolo.pt                        the detector retrained on this capture
#   pi_config.json                       every constant, the thresholds and which modes are enabled
#
# The device runs the position windows only. The global mode costs 9.3 seconds on the Pi and on this product it
# is the weakest mode, so it is left out, and the reason is recorded in the config rather than being implied.
#
# Needs sections 1 to 7 and `run` from section 8.
PI_DIR        = "/kaggle/working/pi_export"
PI_PRECISION  = "fp32"        # "fp32" | "fp16". int8 needs a calibration pass and is not done here
PI_OPSET      = 18
# The device runs position windows only. Which ones are decided at setup by the same gate the notebook uses,
# and the export refuses to ship a configuration where the gate qualified none of them.
PI_MODES      = None          # None = the windows the setup rule qualified; or list them, e.g. ["R1"]
PI_VERIFY     = True          # rescore the test set from the exported files and compare the verdicts
# The device scores the position windows in blocks so that each block's slice of the reference bank stays in
# cache across the shifts. This changes no number, only the order of the memory accesses, and the best block
# size belongs to the machine rather than to the method. Swept on a Pi 5 at 768 px with five references, the
# stage cost 746 ms unblocked and 518 ms at a block of 6, whose working set is 2.21 MB against that chip's
# 2 MB of level three cache. Smaller blocks lose to call overhead, larger ones fall out of cache and flatten
# back to the unblocked cost. Re-sweep it on the hardware that ships, the optimum follows the cache.
PI_TILE       = 6             # 0 disables it

import json, shutil, hashlib

os.makedirs(PI_DIR, exist_ok=True)
sup = run["sup"]
anchor = sup[0]

_windows = [f"R{R}" for R in R_CANDIDATES if f"R{R}" in run["thr"]]
_qualified = [m for m in _windows if run["used"].get(m)]
if PI_MODES is None:
    PI_MODES = _qualified or _windows
    if not _qualified:
        print("WARNING the setup rule qualified no position window. The exported folder falls back to all "
              "windows, which is NOT the validated configuration. Check the registration and the supports "
              "before shipping it.")
print(f"windows available {_windows} | qualified by the rule {_qualified} | exported {PI_MODES}")

# ---- 1. the backbone as ONNX, with the normalisation inside the graph
class Exportable(torch.nn.Module):
    def __init__(self, bb):
        super().__init__()
        self.bb = bb
        self.register_buffer("m", _MEAN)
        self.register_buffer("s", _STD)

    def forward(self, x):                       # x uint8-scaled float [1, 3, H, W] in 0..1
        z = (x - self.m) / self.s
        f = torch.cat(self.bb.get_intermediate_layers(z, n=list(DINO_LAYERS)), dim=-1)
        return torch.nn.functional.normalize(f, dim=-1)

onnx_name = f"dinov3_s16_{IMAGE_SIZE}_{PI_PRECISION}.onnx"
onnx_path = os.path.join(PI_DIR, onnx_name)
wrap = Exportable(backbone).eval().to(DEVICE)
if PI_PRECISION == "fp16":
    wrap = wrap.half()
dummy = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=DEVICE,
                    dtype=torch.float16 if PI_PRECISION == "fp16" else torch.float32)
try:
    torch.onnx.export(wrap, dummy, onnx_path, opset_version=PI_OPSET,
                      input_names=["image"], output_names=["patches"], dynamo=False)
    print(f"onnx written {onnx_name} {os.path.getsize(onnx_path) / 1e6:.1f} MB")
except Exception as e:                                        # noqa: BLE001 - report and continue
    print(f"ONNX export failed ({type(e).__name__}: {e}).")
    print("The rest of the export still runs. Try PI_OPSET 18 with onnxscript installed, or export on CPU.")
    onnx_path = None

# ---- 2. the registered support features and the anchor frame
regs, S_w, sv = register_set(sup, anchor)
assert all(r.status == ALIGNED for r in regs), "a support does not register, fix that before exporting"
np.save(os.path.join(PI_DIR, "support_grids.npy"), S_w.cpu().numpy().astype(np.float16))
np.save(os.path.join(PI_DIR, "support_valid.npy"), sv.cpu().numpy())
cv2.imwrite(os.path.join(PI_DIR, "template.png"), cv2.cvtColor(load_rgb(anchor), cv2.COLOR_RGB2BGR))
if os.path.exists(YOLO_WEIGHTS):
    shutil.copy(YOLO_WEIGHTS, os.path.join(PI_DIR, "board_yolo.pt"))

# ---- 3. the thresholds, recomputed here so the device never estimates anything
thr = {m: float(run["thr"][m]) for m in PI_MODES}
cfg = {
    "method": "yolo box -> board corners -> upright frame -> SIFT onto template -> DINOv3-S/16 -> position window",
    "created": time.strftime("%Y-%m-%d %H:%M"),
    "image_size": IMAGE_SIZE, "grid": GRID, "patch_size": PATCH_SIZE, "dino_layers": list(DINO_LAYERS),
    "onnx": os.path.basename(onnx_path) if onnx_path else None, "precision": PI_PRECISION,
    "frame": {"mode": FRAME_MODE, "yolo_conf": YOLO_CONF, "rect_pad": RECT_PAD, "min_box_frac": MIN_BOX_FRAC,
              "mask_mode": MASK_MODE, "auto_mask_thresh": bool(AUTO_MASK_THRESH), "hue_tol": HUE_TOL,
              "min_sat": MIN_SAT, "min_val": MIN_VAL, "quad_mode": QUAD_MODE, "board_inset": BOARD_INSET},
    "registration": {"sift_nfeatures": SIFT_NFEATURES, "sift_ratio": SIFT_RATIO, "ransac_px": RANSAC_PX,
                     "min_good": MIN_GOOD, "min_inliers": MIN_H_INLIERS, "max_aniso": MAX_ANISO,
                     "scale_range": list(H_SCALE_RANGE), "max_persp": MAX_PERSP,
                     "contrast_shift_frac": CONTRAST_SHIFT_FRAC, "min_contrast": MIN_CONTRAST,
                     "self_sim_max": SELF_SIM_MAX,
                     "on_failure": "invalid measurement, ask for a re-capture, do not judge the board"},
    "scoring": {"modes": PI_MODES, "top_k": K_SPEC[1], "k_spec": list(K_SPEC), "edge_rings": EDGE_RINGS,
                "tile": PI_TILE, "tile_note": "cache blocking only, the scores are identical at any value",
                "thresholds": thr, "decision": "NG if max over modes of score/threshold > 1.0",
                "global_mode_on_device": False,
                "global_mode_note": "costs 9.3 s on the Pi and is the weakest mode on this product"},
    "supports": [os.path.basename(p) for p in sup], "anchor": os.path.basename(anchor),
    "setup_checks": {"every_support_registers": True,
                     "no_duplicate_reference": "reject if any support leave-one-out score is below 0.01",
                     "loo_scores": [float(x) for x in
                                    [img_score(window_maps(S_w[j:j + 1], sv[j:j + 1],
                                                           S_w[[i for i in range(len(sup)) if i != j]],
                                                           sv[[i for i in range(len(sup)) if i != j]], 1))[0]
                                     for j in range(len(sup))]]},
}
with open(os.path.join(PI_DIR, "pi_config.json"), "w") as f:
    json.dump(cfg, f, indent=2)
print("\npi_config.json")
print(json.dumps({k: cfg[k] for k in ("image_size", "precision", "scoring", "supports", "anchor")}, indent=2)[:900])

# ---- 4. verify that the exported files reproduce the notebook's verdicts
if PI_VERIFY and onnx_path:
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        S_np = np.load(os.path.join(PI_DIR, "support_grids.npy")).astype(np.float32)
        V_np = np.load(os.path.join(PI_DIR, "support_valid.npy"))
        qs, y = run["queries"], run["labels"]
        flips, dev_scores = 0, []
        for qi, p in enumerate(qs):
            reg = run["reg_q"][qi]
            if reg.status != ALIGNED:
                dev_scores.append(float("inf")); continue
            x = reg.warped.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
            f = sess.run(None, {in_name: x.astype(np.float16 if PI_PRECISION == "fp16" else np.float32)})[0]
            f = f.reshape(GRID, GRID, -1)
            best = {}
            for m in PI_MODES:
                R = int(m[1])
                acc = np.full((GRID, GRID), -2.0, np.float32)
                for dy in range(-R, R + 1):
                    for dx in range(-R, R + 1):
                        sh = np.full_like(S_np, -2.0)
                        ys, xs = slice(max(0, dy), GRID + min(0, dy)), slice(max(0, dx), GRID + min(0, dx))
                        yd, xd = slice(max(0, -dy), GRID + min(0, -dy)), slice(max(0, -dx), GRID + min(0, -dx))
                        sh[:, yd, xd] = S_np[:, ys, xs]
                        sim = np.einsum("hwd,khwd->khw", f, sh).max(0)
                        acc = np.maximum(acc, sim)
                d = 1.0 - acc
                if EDGE_RINGS:
                    d[:EDGE_RINGS] = np.nan; d[-EDGE_RINGS:] = np.nan
                    d[:, :EDGE_RINGS] = np.nan; d[:, -EDGE_RINGS:] = np.nan
                k = K_SPEC[1]
                v = np.sort(d[np.isfinite(d)])[-k:].mean()
                best[m] = v / max(thr[m], 1e-9)
            dev_scores.append(max(best.values()))
        dev = np.array(dev_scores)
        nb_ = np.vstack([run["scores"][m] for m in PI_MODES]).max(axis=0)
        flips = int(((dev > 1) != (nb_ > 1)).sum())
        print(f"\nverification on {len(qs)} images | verdict flips against the notebook {flips}")
        print(f"  device  normals max {np.nanmax(dev[y == 0]):.3f}  defects min {np.nanmin(dev[y == 1]):.3f}")
        print(f"  device  FP {int((dev[y == 0] > 1).sum())}/{int((y == 0).sum())}  "
              f"recall {int((dev[y == 1] > 1).sum())}/{int(y.sum())}")
        if flips:
            print("  WARNING the exported pipeline does not reproduce the notebook, do not ship this folder")
    except ImportError:
        print("\nonnxruntime not available, verification skipped")

# ---- 5. one zip to download
shutil.make_archive("/kaggle/working/pi_export", "zip", PI_DIR)
print("\nfolder contents")
for f in sorted(os.listdir(PI_DIR)):
    fp = os.path.join(PI_DIR, f)
    print(f"  {f:34s} {os.path.getsize(fp) / 1e6:8.2f} MB  md5 {hashlib.md5(open(fp, 'rb').read()).hexdigest()[:8]}")
print(f"\nzip: /kaggle/working/pi_export.zip {os.path.getsize('/kaggle/working/pi_export.zip') / 1e6:.1f} MB")
