"""Train + evaluate the Win / Draw / Loss result model (LightGBM on positions.csv).

For each mode (aware = real Elos, unaware = no Elo columns) it trains three binary
models (White win, draw, Black win), calibrates each on the val split with Platt
scaling (smooth), and normalises the three so they sum to 1.

Why three binary models: LightGBM cannot force "more Elo advantage -> more White
wins" inside one multiclass model, but it can inside a binary one.
  White-win model : monotone INCREASING in eval_white and elo_diff_white
  Black-win model : monotone DECREASING in the same two features
  Draw model      : never sees elo_diff_white, so raising White's Elo advantage can
                    only push P(White) up and P(Black) down after normalising.

Run from the project root:
  python -m src.models.model_b.train --data data/classical_v1/positions.csv
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from src.common.dataset import load_split
from src.common.metrics import ece, paired_bootstrap, sigmoid_probs, wdl_scores
from src.common.utils import ensure_dir, set_seed
from src.models.model_b.model import (BASE, CHECKPOINTS, HIST, MONO_FEATURES, PlattCalibrator, Wdl,
                                      feature_sets, pick_orientation, prepare)


def tune_top1_bias(P, y):
    """Tune two class offsets on validation data for exact W/D/L top-1 accuracy."""
    logp = np.log(np.clip(P, 1e-12, 1.0))
    bias = np.zeros(3, dtype=float)  # class 0 is fixed because adding a constant changes nothing

    def accuracy(candidate):
        return float(np.mean((logp + candidate[None, :]).argmax(axis=1) == y))

    best = accuracy(bias)
    for span in (1.0, 0.5, 0.2, 0.1, 0.05, 0.02):
        for cls in (1, 2):
            center = bias[cls]
            for value in np.linspace(center - span, center + span, 101):
                trial = bias.copy()
                trial[cls] = value
                score = accuracy(trial)
                if score > best:
                    bias, best = trial, score
    return bias, best


def fit_part(Xtr, ytr, Xva, yva, feats, mono, a):
    import lightgbm as lgb
    m = lgb.LGBMClassifier(objective="binary", n_estimators=2000, learning_rate=0.03, num_leaves=15,
                           min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           reg_lambda=5.0, n_jobs=a.jobs, random_state=a.seed, verbose=-1,
                           monotone_constraints=mono)
    m.fit(Xtr[feats], ytr, eval_set=[(Xva[feats], yva)], eval_metric="binary_logloss",
          callbacks=[lgb.early_stopping(100, verbose=False)])
    iso = PlattCalibrator().fit(m.predict_proba(Xva[feats])[:, 1], yva)
    return m, iso


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/classical_v1/positions.csv")
    ap.add_argument("--out-dir", default=CHECKPOINTS)
    ap.add_argument("--modes", nargs="+", default=["aware", "unaware"])
    ap.add_argument("--mask-history", type=float, default=0.3,
                    help="share of training rows whose history features are hidden (FEN-only robustness)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    ensure_dir(a.out_dir)
    set_seed(a.seed)

    tr, va, te = load_split(a.data)
    orient = pick_orientation(tr)
    Xtr, Xva, Xte = (prepare(d, orient) for d in (tr, va, te))
    ytr, yva, yte = (d["result"].to_numpy() for d in (tr, va, te))
    print(f"positions: train {len(tr):,} | val {len(va):,} | test {len(te):,} ({te['game_id'].nunique()} games)")
    d_rate = float((ytr == 1).mean())
    print(f"draw rate: train {d_rate:.3f} | val {(yva == 1).mean():.3f} | test {(yte == 1).mean():.3f}")

    # baselines: naive (scale 400) and tuned (scale fitted on train)
    ks = np.linspace(150, 900, 31)
    k_best = float(min(ks, key=lambda k: wdl_scores(sigmoid_probs(Xtr["eval_white"], k, d_rate), ytr)[1].mean()))
    base_P = {"naive sigmoid": sigmoid_probs(Xte["eval_white"], 400, d_rate),
              "tuned sigmoid": sigmoid_probs(Xte["eval_white"], k_best, d_rate)}
    print(f"tuned sigmoid scale: {k_best:.0f} cp")

    rng = np.random.default_rng(a.seed)
    Xtr_fit = Xtr.copy()
    Xtr_fit.loc[rng.random(len(Xtr_fit)) < a.mask_history, HIST] = np.nan

    t = pd.DataFrame({"gap": (te["white_elo"] - te["black_elo"]).abs(),
                      "minelo": np.minimum(te["white_elo"], te["black_elo"])})
    slices = {"all positions": np.ones(len(te), bool),
              "endgames": (Xte["endgame_type"] > 0).to_numpy(),
              "balanced (|eval| <= 50)": (Xte["eval_white"].abs() <= 50).to_numpy(),
              "rating gap >= 200": (t["gap"] >= 200).to_numpy(),
              "both players >= 2000": (t["minelo"] >= 2000).to_numpy()}

    summary = {}
    for mode in a.modes:
        print(f"\n=================== {mode.upper()} ===================")
        f_wb, f_d = feature_sets(mode)
        mono_w = [1 if c in MONO_FEATURES else 0 for c in f_wb]
        mono_b = [-1 if c in MONO_FEATURES else 0 for c in f_wb]
        parts = {"w": fit_part(Xtr_fit, (ytr == 0).astype(int), Xva, (yva == 0).astype(int), f_wb, mono_w, a),
                 "d": fit_part(Xtr_fit, (ytr == 1).astype(int), Xva, (yva == 1).astype(int), f_d, [0] * len(f_d), a),
                 "b": fit_part(Xtr_fit, (ytr == 2).astype(int), Xva, (yva == 2).astype(int), f_wb, mono_b, a)}
        model = Wdl(f_wb, f_d, {k: ((lambda X, m=m: m.predict_proba(X)[:, 1]), iso)
                                for k, (m, iso) in parts.items()}, orient)
        Pva_uncalibrated = model.predict(Xva)
        model.top1_bias, val_top1 = tune_top1_bias(Pva_uncalibrated, yva)
        print(f"validation exact W/D/L top-1 after class-bias tuning: {val_top1:.2%} "
              f"(bias {model.top1_bias.round(3).tolist()})")
        P = model.predict(Xte)
        allP = {**base_P, "LightGBM (ours)": P}
        sc = {k: wdl_scores(v, yte) for k, v in allP.items()}

        for name, mask in slices.items():
            if mask.sum() < 50:
                continue
            print(f"\n{name}  (n = {int(mask.sum()):,})")
            for j, metric in enumerate(("Brier", "log-loss")):
                vals = "  ".join(f"{k.split(' ')[0]} {sc[k][j][mask].mean():.4f}" for k in allP)
                A = pd.DataFrame({"game_id": te["game_id"][mask].to_numpy(), "v": sc["LightGBM (ours)"][j][mask]})
                B = pd.DataFrame({"game_id": te["game_id"][mask].to_numpy(), "v": sc["tuned sigmoid"][j][mask]})
                pt, lo, hi = paired_bootstrap(A, B, "v", a.boot, a.seed)
                tag = "better" if hi < 0 else ("worse" if lo > 0 else "not clear")
                print(f"  {metric:8s} {vals}  | ours - tuned {pt:+.4f} [{lo:+.4f}, {hi:+.4f}] {tag}")

        print("\ncalibration on test (mean predicted vs observed | ECE):")
        for i, nm in enumerate(("White win", "Draw", "Black win")):
            yi = (yte == i).astype(int)
            print(f"  {nm:10s} {P[:, i].mean():.3f} vs {yi.mean():.3f} | ECE {ece(P[:, i], yi):.4f}")

        Xh = Xte.copy(); Xh[HIST] = np.nan
        print(f"log-loss with history hidden (FEN-only): {wdl_scores(model.predict(Xh), yte)[1].mean():.4f}"
              f"  (with history: {sc['LightGBM (ours)'][1].mean():.4f})")

        if mode == "aware":
            Xs = Xte.copy(); Xs["elo_diff_white"] += 200  # same elo_mean, White +200 stronger
            P2 = model.predict(Xs)
            vw, vb = int((P2[:, 0] < P[:, 0] - 1e-9).sum()), int((P2[:, 2] > P[:, 2] + 1e-9).sum())
            print(f"\n+200 Elo sanity check on {len(te):,} test positions: "
                  f"P(White) fell in {vw}, P(Black) rose in {vb}  (both must be 0)")
            print(f"mean P(White) {P[:, 0].mean():.3f} -> {P2[:, 0].mean():.3f}, "
                  f"mean P(Black) {P[:, 2].mean():.3f} -> {P2[:, 2].mean():.3f}")

        import joblib
        for k, (m, iso) in parts.items():
            m.booster_.save_model(os.path.join(a.out_dir, f"result_{mode}_{k}.txt"))
        joblib.dump({k: iso for k, (m, iso) in parts.items()}, os.path.join(a.out_dir, f"result_{mode}_calibrators.joblib"))
        summary[mode] = {"features_white_black": f_wb, "features_draw": f_d,
                         "top1_bias": model.top1_bias.tolist(),
                         "log_loss": {k: float(v[1].mean()) for k, v in sc.items()},
                         "brier": {k: float(v[0].mean()) for k, v in sc.items()}}

    with open(os.path.join(a.out_dir, "result_meta.json"), "w") as f:
        json.dump({"maia_orientation": orient, "draw_rate_train": d_rate, "tuned_sigmoid_scale": k_best,
                   "modes": summary}, f, indent=2)
    print(f"\nsaved models, calibrators and result_meta.json to {a.out_dir}")


if __name__ == "__main__":
    main()
