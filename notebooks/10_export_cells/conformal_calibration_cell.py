# ============================== CONFORMAL CALIBRATION OF THE PASS LINE ==============================
# Five references rank boards well, but no rule that reads only those five can place the line reliably,
# and the synthetic-defect experiment showed why a batch-level target is the wrong one. If the line is the
# largest score of n known-good boards, the chance that the largest of all normal boards falls inside those
# n is only n / (n + m) for m boards under test, whatever the detector. A batch with zero false positives
# cannot be promised from a handful of normals.
#
# What CAN be promised is a per-board rate. Take the line as the largest score of n calibration boards. If
# the calibration boards and the boards under test are exchangeable, a new good board exceeds that line
# with probability exactly 1 / (n + 1). More generally the k-th smallest of n scores, with
# k = ceil((n + 1)(1 - alpha)), gives a false-positive rate between alpha - 1 / (n + 1) and alpha. This is
# split conformal calibration. It needs no defective board, it tells the installer how many good boards to
# photograph, and its guarantee does not depend on the backbone, the windows or the fusion.
#
# The score is the notebook's own fused score, each position window divided by its leave-one-out
# threshold and the largest taken, so A3 is this same score with the line at 1.0. Because it is one number
# per board the 1 / (n + 1) result applies exactly, unlike the per-mode calibration in the synthetic cell.
#
# WHAT IS TESTED
#   random split   calibration boards drawn at random from the held-out normals. Exchangeable by
#                  construction, so the measured rate should sit on 1 / (n + 1). This checks the claim.
#   time split     calibration = the n earliest held-out normals by capture time, test = the rest. This is
#                  how an installer would actually do it, and it breaks exchangeability whenever the line
#                  drifts. The gap to the random split is the price of drift.
#
# PREDICTION, written before the first run. Random split on 1 / (n + 1) within sampling noise, and the batch
# zero-false-positive rate on n / (n + m). Time split at or above the random split, by an amount that grows
# with session drift, so larger on the old capture than on the controlled recapture.
#
# Needs sections 1 to 8. No synthetic defects, no retraining. Everything runs inside a function and the only
# name left behind is `conf_results`.
import math as _math
import re as _re
import time as _time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CONF_N_DRAWS  = 30              # reference draws, t = 0..5 pick the same five supports as section 9
CONF_SPLITS   = 20              # random calibration splits per draw and per n
CONF_N_LIST   = [3, 5, 8, 12, 16, 20]   # calibration boards; values leaving fewer than CONF_MIN_EVAL are dropped
CONF_ALPHAS   = [0.10, 0.05]    # target per-board false-positive rates
CONF_MIN_EVAL = 5               # boards that must remain under test
CONF_MODES    = [f"R{R}" for R in R_CANDIDATES]   # the position windows, which is what the device runs
CONF_SEED     = 20260927
# Where each board's score comes from.
#   "windows"  the position windows above, every image registered once onto one fixed anchor. Fast, and right
#              for a product the rule always runs with position windows, such as the perfboard.
#   "rule"     run_pipeline for every draw, so the automatic rule decides the modes for that draw, GLOBAL
#              included, and the score is exactly the FUSE score of section 9. Slower, and the right choice
#              for a product where the rule may fall back to GLOBAL, such as the Arduino.
CONF_SCORE    = "windows"


def _conf_stamp(p):
    """capture time from the file name, e.g. calib_normal_20260919_005718_0001.jpg -> 20260919005718"""
    m = _re.search(r"(\d{8})_(\d{6})", os.path.basename(str(p)))
    return m.group(1) + m.group(2) if m else ""


def _conf_run():
    t0 = _time.time()
    score_desc = ("FUSE of the modes the automatic rule picks in each draw" if CONF_SCORE == "rule"
                  else "fused " + "+".join(CONF_MODES) + " over each LOO threshold")
    print("pre-registered: " + ", ".join(f"{k}={v}" for k, v in [
        ("draws", CONF_N_DRAWS), ("splits", CONF_SPLITS), ("n", CONF_N_LIST), ("alpha", CONF_ALPHAS),
        ("score", score_desc)]))
    draws = _conf_scores_rule() if CONF_SCORE == "rule" else _conf_scores_windows()
    if not draws:
        raise RuntimeError("no draw could be scored")
    H = min(len(d["s_h"]) for d in draws)
    n_list = [n for n in CONF_N_LIST if n <= H - CONF_MIN_EVAL]
    print(f"{len(draws)} draws scored, {H} held-out normals and {len(draws[0]['s_d'])} defects per draw, "
          f"n tested {n_list} | {(_time.time() - t0):.0f}s")
    return _conf_analyse(draws, H, n_list, t0)


def _conf_scores_rule():
    """every draw through the notebook's own run_pipeline, so the rule, the anchor and the modes are its own"""
    from collections import Counter
    draws, used, invalid = [], Counter(), 0
    for t in range(CONF_N_DRAWS):
        rng = np.random.default_rng(SEED + t)                      # identical to section 9 for t < N_TRIALS
        sup = [ref_pool[i] for i in rng.choice(len(ref_pool), SHOT, replace=False)]
        sset = {str(x) for x in sup}
        held = [p for p in ref_pool if str(p) not in sset]
        r = run_pipeline(sup, held + list(paths["defect"]), verbose=False)
        sc = np.asarray(r["scores"]["FUSE"], float)
        sh, sd = sc[:len(held)], sc[len(held):]
        okh, okd = np.isfinite(sh), np.isfinite(sd)
        invalid += int((~okh).sum() + (~okd).sum())
        modes = "+".join(r["fuse_modes"])
        used[modes] += 1
        draws.append({"t": t, "s_h": sh[okh], "s_d": sd[okd],
                      "stamp": np.array([_conf_stamp(p) for p in held])[okh]})
        print(f"  draw {t:2d}  modes {modes:<18s} A3 FP {int((sh[okh] > 1).sum())}/{int(okh.sum())}  "
              f"recall {int((sd[okd] > 1).sum())}/{int(okd.sum())}")
    print("modes the rule chose: " + ", ".join(f"{k} in {v} draws" for k, v in used.most_common()))
    if invalid:
        print(f"{invalid} board-draw pairs could not be aligned for a position mode and are left out, as the "
              f"device would report them INVALID")
    return draws


def _conf_scores_windows():
    t0 = _time.time()
    # ------------------------------------------------------------ 1. features, once
    anchor = run["sup"][0] if isinstance(globals().get("run"), dict) and run.get("sup") else ref_pool[0]
    allp = list(ref_pool) + list(paths["defect"])
    regs, Fw, pv = register_set(allp, anchor)
    key = {str(p): i for i, p in enumerate(allp)}
    ok = np.array([r.status == ALIGNED for r in regs])
    is_def = np.array([i >= len(ref_pool) for i in range(len(allp))])
    print(f"anchor {os.path.basename(str(anchor))} | registered {int(ok[~is_def].sum())}/{int((~is_def).sum())} "
          f"normals, {int(ok[is_def].sum())}/{int(is_def.sum())} defects | unregistered boards are INVALID on the "
          f"device and are left out here")

    # ------------------------------------------------------------ 2. one fused score per board, per draw
    draws = []
    for t in range(CONF_N_DRAWS):
        rng = np.random.default_rng(SEED + t)                      # identical to section 9 for t < N_TRIALS
        sup = [ref_pool[i] for i in rng.choice(len(ref_pool), SHOT, replace=False)]
        si = [key[str(p)] for p in sup]
        if not all(ok[si]):
            continue
        sset = {str(s) for s in sup}
        held = [key[str(p)] for p in ref_pool if str(p) not in sset and ok[key[str(p)]]]
        ev_d = [int(i) for i in np.where(ok & is_def)[0]]
        S, SV = Fw[si], pv[si]
        rh, rd = [], []
        for m in CONF_MODES:
            R = int(m[1])
            loo = []
            for j in range(SHOT):
                rest = [k for k in range(SHOT) if k != j]
                loo.append(float(img_score(window_maps(S[j:j + 1], SV[j:j + 1], S[rest], SV[rest], R))[0]))
            thr = max(float(np.nanmax(loo)), 1e-9)
            rh.append(img_score(window_maps(Fw[held], pv[held], S, SV, R)) / thr)
            rd.append(img_score(window_maps(Fw[ev_d], pv[ev_d], S, SV, R)) / thr)
        draws.append({"t": t, "s_h": np.vstack(rh).max(0), "s_d": np.vstack(rd).max(0),
                      "stamp": np.array([_conf_stamp(allp[i]) for i in held])})
    if not draws:
        raise RuntimeError("no draw had all five supports registered onto the anchor")
    return draws


def _conf_analyse(draws, H, n_list, t0):
    # ------------------------------------------------------------ 3. A3, the line at 1.0, no calibration
    a3_fp = np.array([(d["s_h"] > 1).mean() for d in draws])
    a3_rec = np.array([(d["s_d"] > 1).mean() for d in draws])
    a3_zero = np.array([(d["s_h"] > 1).sum() == 0 for d in draws])
    print(f"\nA3, line at 1.0 from the five references alone, no guarantee of any kind")
    print(f"  per-board false-positive rate {a3_fp.mean():.3f}  (draws range {a3_fp.min():.3f} to {a3_fp.max():.3f})")
    print(f"  recall {a3_rec.mean():.3f} | zero false positives over all {H} normals in {a3_zero.mean():.0%} of draws")

    # ------------------------------------------------------------ 4. random split, the max-of-n line
    rng = np.random.default_rng(CONF_SEED)
    rows, per_draw = [], {}
    for n in n_list:
        fp, rec, zero, zth, dm = [], [], [], [], []
        for d in draws:
            h = d["s_h"]
            m_ = len(h) - n
            fpd = []
            for _ in range(CONF_SPLITS):
                perm = rng.permutation(len(h))
                tau = h[perm[:n]].max()
                ev = h[perm[n:]]
                fpd.append((ev > tau).mean())
                rec.append((d["s_d"] > tau).mean())
                zero.append((ev > tau).sum() == 0)
                zth.append(n / (n + m_))
            fp.extend(fpd)
            dm.append(np.mean(fpd))
        per_draw[n] = np.array(dm)
        rows.append({"n": n, "theory FP 1/(n+1)": 1 / (n + 1), "measured FP": np.mean(fp),
                     "FP draws p10": np.quantile(dm, 0.10), "FP draws p90": np.quantile(dm, 0.90),
                     "recall": np.mean(rec), "zero-FP batch theory": np.mean(zth),
                     "zero-FP batch measured": np.mean(zero)})
    rand = pd.DataFrame(rows).set_index("n")
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 200):
        print("\nrandom split, line = largest score of n calibration boards")
        print(rand.to_string())
    dev = float((rand["measured FP"] - rand["theory FP 1/(n+1)"]).abs().max())
    print(f"largest gap between measured and 1/(n+1) {dev:.3f}. The claim holds if this is sampling noise, "
          f"a few hundredths at these sample sizes")

    # ------------------------------------------------------------ 5. target rates, the general conformal line
    arows = []
    rng = np.random.default_rng(CONF_SEED + 1)
    for a in CONF_ALPHAS:
        n_min = _math.ceil(1 / a) - 1
        for n in n_list:
            k = _math.ceil((n + 1) * (1 - a))
            if k > n:
                arows.append({"alpha": a, "n": n, "k": k, "reachable": "no, n too small", "measured FP": np.nan,
                              "guaranteed band": "", "recall": np.nan})
                continue
            fp, rec = [], []
            for d in draws:
                h = d["s_h"]
                for _ in range(CONF_SPLITS):
                    perm = rng.permutation(len(h))
                    tau = np.sort(h[perm[:n]])[k - 1]
                    fp.append((h[perm[n:]] > tau).mean())
                    rec.append((d["s_d"] > tau).mean())
            arows.append({"alpha": a, "n": n, "k": k, "reachable": "yes", "measured FP": np.mean(fp),
                          "guaranteed band": f"{max(0.0, a - 1 / (n + 1)):.3f} to {a:.3f}", "recall": np.mean(rec)})
        print(f"alpha {a:.2f} needs at least n = {n_min} calibration boards")
    alph = pd.DataFrame(arows)
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 200):
        print("\ntarget rate, line = k-th smallest of n, k = ceil((n+1)(1-alpha))")
        print(alph.to_string(index=False))

    # ------------------------------------------------------------ 6. time split, what drift costs
    trows = []
    has_time = all((d["stamp"] != "").all() for d in draws)
    if has_time:
        for n in n_list:
            fp, rec = [], []
            for d in draws:
                order = np.argsort(d["stamp"], kind="stable")
                h = d["s_h"][order]
                tau = h[:n].max()
                fp.append((h[n:] > tau).mean())
                rec.append((d["s_d"] > tau).mean())
            trows.append({"n": n, "theory FP 1/(n+1)": 1 / (n + 1), "random split FP": rand.loc[n, "measured FP"],
                          "time split FP": np.mean(fp), "time split recall": np.mean(rec)})
        tim = pd.DataFrame(trows).set_index("n")
        with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 200):
            print("\ntime split, calibrate on the earliest n boards, test on the later ones")
            print(tim.to_string())
        excess = float((tim["time split FP"] - tim["random split FP"]).mean())
        print(f"mean excess of the time split over the random split {excess:+.3f}. Positive means later boards "
              f"drift above the early calibration, which is the exchangeability the guarantee needs, failing")
    else:
        tim = pd.DataFrame()
        print("\ntime split skipped, some file names carry no capture time")

    # ------------------------------------------------------------ 7. figure
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    ns = np.array(n_list)
    grid = np.linspace(min(ns), max(ns), 200)
    ax[0].plot(grid, 1 / (grid + 1), color="black", lw=1.5, label="theory 1/(n+1)")
    ax[0].plot(ns, rand["measured FP"], "o-", color="#2c5aa0", label="measured, random split")
    ax[0].fill_between(ns, rand["FP draws p10"], rand["FP draws p90"], color="#2c5aa0", alpha=0.15,
                       label="draws p10 to p90")
    if len(tim):
        ax[0].plot(ns, tim["time split FP"], "s--", color="#c0392b", label="measured, time split")
    ax[0].axhline(a3_fp.mean(), color="#7f8c8d", ls=":", label=f"A3 line at 1.0 ({a3_fp.mean():.3f})")
    ax[0].set_xlabel("calibration boards n"); ax[0].set_ylabel("per-board false-positive rate")
    ax[0].set_title("A guarantee that holds when the boards are exchangeable"); ax[0].legend(fontsize=8)
    ax[1].plot(ns, rand["recall"], "o-", color="#2c5aa0", label="max-of-n line, random split")
    if len(tim):
        ax[1].plot(ns, tim["time split recall"], "s--", color="#c0392b", label="max-of-n line, time split")
    ax[1].axhline(a3_rec.mean(), color="#7f8c8d", ls=":", label=f"A3 ({a3_rec.mean():.3f})")
    ax[1].set_xlabel("calibration boards n"); ax[1].set_ylabel("recall"); ax[1].set_ylim(0, 1.02)
    ax[1].set_title("What the guarantee costs in missed defects"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.show()

    print(f"\ndone in {(_time.time() - t0):.0f}s")
    return {"a3": {"fp": a3_fp, "recall": a3_rec, "zero_batch": a3_zero}, "random": rand, "alpha": alph,
            "time": tim, "per_draw_fp": per_draw, "held_out_normals": H, "n_list": n_list}


conf_results = _conf_run()
