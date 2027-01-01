# ============================== INT8 EXPORT FOR THE PI ==============================
# The fp32 export is honest about one shortcut: the support features are computed by the torch backbone while
# the device computes query features with ONNX. At fp32 the two agree closely enough that the verification
# found no verdict flips. At int8 they would not, so this cell computes the support features with the
# quantised graph itself, and recomputes the thresholds from those features using the same pre-registered
# rule. Nothing here chooses a number, the rule chooses it and this cell reports what the rule chose.
#
# Calibration uses the registered canonical frames, which is exactly what the device feeds the backbone.
# Calibrating on anything else measures the wrong distribution.
#
# Needs sections 1 to 7 and `run` from section 8.
PI_DIR_Q   = "/kaggle/working/pi_export_int8"
Q_CALIB_N  = 24            # calibration frames for minmax, each one is a forward pass
Q_CALIB_N_HIST = 4         # calibration frames for the histogram methods, see the note below
Q_ACT      = "uint8"       # "uint8" | "int8", uint8 activations cover more of the ARM kernels
Q_CALIB    = "percentile"  # "minmax" | "percentile" | "entropy"
Q_PCTL     = 99.999        # percentile only, the share of activation mass the range must cover
Q_MODES    = None          # None = the windows the setup rule qualified
Q_VERIFY   = True
# A transformer has a few activation channels whose magnitude dwarfs the rest. MinMax stretches the range to
# reach them and spends almost every code on empty space, which is why the first run tripled the distance
# between two photographs of the same board. Percentile clips those outliers instead.
#
# The histogram methods cost far more memory than MinMax. MinMax augments the graph to emit two scalars per
# tensor, a histogram needs the tensor itself, and the runtime accumulates every calibration pass before it
# merges them. One forward at 768 holds roughly two gigabytes of intermediates, most of it attention
# probabilities, so twenty four passes is tens of gigabytes and the kernel dies. Hence the smaller count and
# the flush after every pass. A single frame already gives one activation sample per token per channel, so a
# handful of frames estimates a percentile perfectly well.

import json, os, shutil, hashlib, time
import numpy as np
import torch

os.makedirs(PI_DIR_Q, exist_ok=True)
sup = run["sup"]
anchor = sup[0]

_windows = [f"R{R}" for R in R_CANDIDATES if f"R{R}" in run["thr"]]
_qualified = [m for m in _windows if run["used"].get(m)]
if Q_MODES is None:
    Q_MODES = _qualified or _windows
print(f"windows {_windows} | qualified {_qualified} | exporting {Q_MODES}")


# ---- 1. the fp32 graph, normalisation inside it so the device hands over raw 0..1 pixels
class Exportable(torch.nn.Module):
    def __init__(self, bb):
        super().__init__()
        self.bb = bb
        self.register_buffer("m", _MEAN)
        self.register_buffer("s", _STD)

    def forward(self, x):
        z = (x - self.m) / self.s
        f = torch.cat(self.bb.get_intermediate_layers(z, n=list(DINO_LAYERS)), dim=-1)
        return torch.nn.functional.normalize(f, dim=-1)


fp32_path = os.path.join(PI_DIR_Q, f"dinov3_s16_{IMAGE_SIZE}_fp32_src.onnx")
torch.onnx.export(Exportable(backbone).eval().to(DEVICE),
                  torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=DEVICE),
                  fp32_path, opset_version=18, input_names=["image"], output_names=["patches"], dynamo=False)
print(f"fp32 source graph {os.path.getsize(fp32_path) / 1e6:.1f} MB")

# ---- 2. calibration frames, registered exactly as the device registers them
_want = Q_CALIB_N if Q_CALIB == "minmax" else Q_CALIB_N_HIST
cal_pool = [p for p in ref_pool if str(p) not in {str(x) for x in sup}][:_want]
cal_regs, _, _ = register_set(cal_pool, anchor)
cal_x = [r.warped.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
         for r in cal_regs if r.status == ALIGNED]
print(f"calibration frames {len(cal_x)} of {_want} requested, the rest did not register")
assert len(cal_x) >= min(2, _want), "too few calibration frames registered, widen the pool"

from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)


class Frames(CalibrationDataReader):
    def __init__(self, xs):
        self.left = list(xs)

    def get_next(self):
        return {"image": self.left.pop()} if self.left else None


q_name = f"dinov3_s16_{IMAGE_SIZE}_int8_{Q_CALIB}.onnx"
q_path = os.path.join(PI_DIR_Q, q_name)
_method = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
           "entropy": CalibrationMethod.Entropy}[Q_CALIB]
_extra = {"ActivationSymmetric": Q_ACT == "int8", "WeightSymmetric": True}
if Q_CALIB != "minmax":
    # merge and discard after every pass instead of holding all of them, this is what kills the kernel
    _extra["CalibMaxIntermediateOutputs"] = 1
if Q_CALIB == "percentile":
    _extra["CalibPercentile"] = Q_PCTL          # the option is named CalibPercentile, a plain "percentile" is ignored
t0 = time.time()
quantize_static(fp32_path, q_path, Frames(cal_x), quant_format=QuantFormat.QDQ,
                calibrate_method=_method,
                activation_type=QuantType.QUInt8 if Q_ACT == "uint8" else QuantType.QInt8,
                weight_type=QuantType.QInt8, per_channel=True, extra_options=_extra)
print(f"int8 graph {os.path.getsize(q_path) / 1e6:.1f} MB in {time.time() - t0:.0f}s "
      f"| calibration {Q_CALIB}{f' at {Q_PCTL}' if Q_CALIB == 'percentile' else ''}")

# ---- 3. every feature from here on comes from the quantised graph, the supports included
import onnxruntime as ort

sess = ort.InferenceSession(q_path, providers=["CPUExecutionProvider"])
IN = sess.get_inputs()[0].name


def qfeat(warped):
    """one registered frame through the int8 graph, shaped like the notebook's feature grids"""
    x = warped.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    f = sess.run(None, {IN: x})[0].reshape(GRID, GRID, -1)
    return torch.from_numpy(f.astype(np.float32)).to(DEVICE)   # the notebook's scoring runs on DEVICE


sup_regs, _, sv = register_set(sup, anchor)
assert all(r.status == ALIGNED for r in sup_regs), "a support does not register, fix that before exporting"
Sq = torch.stack([qfeat(r.warped) for r in sup_regs])
print(f"support features from the int8 graph {tuple(Sq.shape)}")

# how much of the feature survived quantisation, measured directly rather than inferred from the thresholds
F32 = extract([r.warped for r in sup_regs])
cos = (F32 * Sq).sum(-1).flatten()
q05, q50 = [float(torch.quantile(cos, x)) for x in (0.05, 0.50)]
print(f"feature fidelity, cosine between the fp32 and the int8 vector of the same patch")
print(f"  median {q50:.4f}  5th percentile {q05:.4f}  worst {float(cos.min()):.4f}")
if q50 < 0.95:
    print("  the quantised features are not the same features. Expect the leave-one-out distances to inflate,")
    print("  and read the margin below rather than the thresholds, an inflated threshold is not itself a failure")


# ---- 4. the same threshold rule, applied to the int8 features
def loo_scores(S, V, R):
    """rule A3, the leave-one-out score of every support, unchanged from the notebook"""
    k = S.shape[0]
    out = []
    for j in range(k):
        keep = [i for i in range(k) if i != j]
        out.append(float(img_score(window_maps(S[j:j + 1], V[j:j + 1], S[keep], V[keep], R))[0]))
    return out


loo = {m: loo_scores(Sq, sv, int(m[1])) for m in Q_MODES}
thr = {m: float(max(v)) for m, v in loo.items()}
print("\nthresholds the rule chose on int8 features")
for m in Q_MODES:
    print(f"  {m}  thr {thr[m]:.4f}   fp32 was {run['thr'][m]:.4f}   "
          f"inflated {thr[m] / max(run['thr'][m], 1e-9):.2f}x   loo {[round(x, 4) for x in loo[m]]}")
if min(min(v) for v in loo.values()) < 0.01:
    print("  WARNING a leave-one-out score is near zero, two references are probably the same photo")

# ---- 5. the rest of the folder
np.save(os.path.join(PI_DIR_Q, "support_grids.npy"), Sq.cpu().numpy().astype(np.float16))
np.save(os.path.join(PI_DIR_Q, "support_valid.npy"), sv.cpu().numpy())
cv2.imwrite(os.path.join(PI_DIR_Q, "template.png"), cv2.cvtColor(load_rgb(anchor), cv2.COLOR_RGB2BGR))
if os.path.exists(YOLO_WEIGHTS):
    shutil.copy(YOLO_WEIGHTS, os.path.join(PI_DIR_Q, "board_yolo.pt"))
os.remove(fp32_path)

cfg = {
    "method": "yolo box -> board corners -> upright frame -> SIFT onto template -> DINOv3-S/16 int8 -> window",
    "created": time.strftime("%Y-%m-%d %H:%M"),
    "image_size": IMAGE_SIZE, "grid": GRID, "patch_size": PATCH_SIZE, "dino_layers": list(DINO_LAYERS),
    "onnx": q_name, "precision": "int8",
    "quantisation": {"scheme": "static QDQ", "activations": Q_ACT, "weights": "int8 per channel",
                     "calibration_method": Q_CALIB, "percentile": Q_PCTL if Q_CALIB == "percentile" else None,
                     "feature_fidelity_median_cosine": round(q50, 4),
                     "calibration_frames": len(cal_x),
                     "calibration_source": "registered canonical frames, the tensor the device feeds",
                     "support_features": "computed with this graph, not with torch"},
    "frame": {"mode": FRAME_MODE, "yolo_conf": YOLO_CONF, "rect_pad": RECT_PAD, "min_box_frac": MIN_BOX_FRAC,
              "mask_mode": MASK_MODE, "auto_mask_thresh": bool(AUTO_MASK_THRESH), "hue_tol": HUE_TOL,
              "min_sat": MIN_SAT, "min_val": MIN_VAL, "quad_mode": QUAD_MODE, "board_inset": BOARD_INSET},
    "registration": {"sift_nfeatures": SIFT_NFEATURES, "sift_ratio": SIFT_RATIO, "ransac_px": RANSAC_PX,
                     "min_good": MIN_GOOD, "min_inliers": MIN_H_INLIERS, "max_aniso": MAX_ANISO,
                     "scale_range": list(H_SCALE_RANGE), "max_persp": MAX_PERSP,
                     "contrast_shift_frac": CONTRAST_SHIFT_FRAC, "min_contrast": MIN_CONTRAST,
                     "self_sim_max": SELF_SIM_MAX,
                     "on_failure": "invalid measurement, ask for a re-capture, do not judge the board"},
    "scoring": {"modes": Q_MODES, "top_k": K_SPEC[1], "k_spec": list(K_SPEC), "edge_rings": EDGE_RINGS,
                "thresholds": thr, "decision": "NG if max over modes of score/threshold > 1.0",
                "global_mode_on_device": False},
    "supports": [os.path.basename(p) for p in sup], "anchor": os.path.basename(anchor),
    "setup_checks": {"every_support_registers": True, "loo_scores": {m: loo[m] for m in Q_MODES}},
}
with open(os.path.join(PI_DIR_Q, "pi_config.json"), "w") as f:
    json.dump(cfg, f, indent=2)

# ---- 6. does the int8 folder still make the same calls as the fp32 notebook
if Q_VERIFY:
    qs, y = run["queries"], run["labels"]
    dev = []
    for qi, p in enumerate(qs):
        reg = run["reg_q"][qi]
        if reg.status != ALIGNED:
            dev.append(float("inf"))
            continue
        fq = qfeat(reg.warped)[None]
        pvq = reg.pvalid if torch.is_tensor(reg.pvalid) else torch.from_numpy(reg.pvalid).to(DEVICE)
        dev.append(max(float(img_score(window_maps(fq, pvq[None], Sq, sv, int(m[1])))[0]) / thr[m]
                       for m in Q_MODES))
    dev = np.array(dev)
    nb = np.vstack([run["scores"][m] for m in Q_MODES]).max(axis=0)
    flips = int(((dev > 1) != (nb > 1)).sum())
    print(f"\nverification on {len(qs)} images | verdict flips against the fp32 notebook {flips}")
    print(f"  int8  normals max {np.nanmax(dev[y == 0]):.3f}  defects min {np.nanmin(dev[y == 1]):.3f}  "
          f"margin {np.nanmin(dev[y == 1]) - np.nanmax(dev[y == 0]):+.4f}")
    print(f"  fp32  normals max {np.nanmax(nb[y == 0]):.3f}  defects min {np.nanmin(nb[y == 1]):.3f}  "
          f"margin {np.nanmin(nb[y == 1]) - np.nanmax(nb[y == 0]):+.4f}")
    print(f"  int8  FP {int((dev[y == 0] > 1).sum())}/{int((y == 0).sum())}  "
          f"recall {int((dev[y == 1] > 1).sum())}/{int(y.sum())}")
    if np.nanmin(dev[y == 1]) <= np.nanmax(dev[y == 0]):
        print("  REJECT int8 destroys the separation on this product, ship the fp32 folder")
    elif flips:
        print("  int8 separates but moves verdicts, decide on the margin above, do not ship blind")
    else:
        print("  int8 reproduces every fp32 verdict, this folder is shippable once the device agrees")

shutil.make_archive("/kaggle/working/pi_export_int8", "zip", PI_DIR_Q)
print("\nfolder")
for f in sorted(os.listdir(PI_DIR_Q)):
    fp = os.path.join(PI_DIR_Q, f)
    print(f"  {f:36s} {os.path.getsize(fp) / 1e6:8.2f} MB  md5 {hashlib.md5(open(fp, 'rb').read()).hexdigest()[:8]}")
