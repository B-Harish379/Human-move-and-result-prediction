"""Train + evaluate the human move model (LightGBM on moves.csv).

Trains two models:
  aware   : real Elos and Maia2 probabilities at those Elos
  unaware : no Elo columns; Maia2 probabilities at the fixed baseline Elo (2000)

Compared on the TEST split against raw Maia2 and Stockfish's top move.

Run from the project root:
  python -m src.models.model_a.train --data data/classical_v1/moves.csv
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from src.common.dataset import load_split
from src.common.metrics import (fit_temperature, normalize_by_pid, paired_bootstrap,
                                position_table, softmax_by_pid, summarize)
from src.common.utils import ensure_dir, set_seed
from src.models.model_a.model import CHECKPOINTS, add_relative, features_for


def train(mode, tr, va, a):
    import lightgbm as lgb
    feats = features_for(mode)
    cb = [lgb.early_stopping(100, verbose=False)]
    common = dict(n_estimators=3000, learning_rate=0.03, num_leaves=31, min_child_samples=100,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                  n_jobs=a.jobs, random_state=a.seed, verbose=-1)
    if a.objective == "binary":
        model = lgb.LGBMClassifier(objective="binary", **common)
        model.fit(tr[feats], tr["label"], eval_set=[(va[feats], va["label"])],
                  eval_metric="binary_logloss", callbacks=cb)
        score = lambda d: model.predict(d[feats], raw_score=True)
    else:  # lambdarank: rows of one position must be contiguous
        gs = lambda d: d.groupby("pid", sort=False).size().to_numpy()
        model = lgb.LGBMRanker(objective="lambdarank", **common)
        model.fit(tr[feats], tr["label"], group=gs(tr), eval_set=[(va[feats], va["label"])],
                  eval_group=[gs(va)], eval_at=[1, 3], callbacks=cb)
        score = lambda d: model.predict(d[feats])
    return model, feats, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/classical_v1/moves.csv")
    ap.add_argument("--out-dir", default=CHECKPOINTS)
    ap.add_argument("--objective", choices=["binary", "lambdarank"], default="binary")
    ap.add_argument("--modes", nargs="+", default=["aware", "unaware"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    ensure_dir(a.out_dir)
    set_seed(a.seed)

    tr, va, te = (add_relative(d) for d in load_split(a.data, sort_by="pid"))
    print(f"rows: train {len(tr):,} | val {len(va):,} | test {len(te):,} "
          f"({te['pid'].nunique():,} test positions, {te['game_id'].nunique()} games)")

    results = {}
    for mode in a.modes:
        print(f"\n=== {mode.upper()} ===")
        maia_col = "maia_prob" if mode == "aware" else "maia_prob_base"
        model, feats, score = train(mode, tr, va, a)

        # share of val positions where the played move was not a candidate
        eps = float(np.clip(1 - va.groupby("pid")["label"].max().mean(), 1e-3, 0.5))
        T = fit_temperature(va, score(va), eps)
        tau = fit_temperature(va, va["sf_cp_after"].to_numpy(), eps, lo=5, hi=500)

        q = {"raw Maia2": normalize_by_pid(te["pid"], te[maia_col]),
             "Stockfish top move": softmax_by_pid(te["pid"], te["sf_cp_after"], tau),
             "LightGBM (ours)": softmax_by_pid(te["pid"], score(te), T)}
        pos = {k: position_table(te, v, eps) for k, v in q.items()}

        print(f"eps (not-a-candidate mass) {eps:.3f} | model temperature {T:.2f} | SF temperature {tau:.0f} cp")
        print(f"{'model':22s} {'top-1':>7s} {'top-3':>7s} {'log-loss':>9s}")
        for k, p in pos.items():
            s = summarize(p)
            print(f"{k:22s} {s['top1']:7.3f} {s['top3']:7.3f} {s['logloss']:9.3f}")

        print("\nours minus baseline (95% interval, resampling games):")
        results[mode] = {"summary": {k: summarize(p) for k, p in pos.items()}, "diff": {}}
        for base in ("raw Maia2", "Stockfish top move"):
            for col, name in (("top1", "top-1"), ("top3", "top-3"), ("ll", "log-loss")):
                pt, lo, hi = paired_bootstrap(pos["LightGBM (ours)"], pos[base], col, a.boot, a.seed)
                tag = "better" if (lo > 0 if col != "ll" else hi < 0) else ("worse" if (hi < 0 if col != "ll" else lo > 0) else "not clear")
                print(f"  vs {base:19s} {name:8s} {pt:+.4f}  [{lo:+.4f}, {hi:+.4f}]  {tag}")
                results[mode]["diff"][f"{base}|{col}"] = [pt, lo, hi]

        keep = (q["LightGBM (ours)"] * (1 - eps) >= 0.01)
        print(f"\nmoves at >= 1% per position (test): "
              f"{pd.Series(keep).groupby(te['pid'].to_numpy()).sum().mean():.2f} on average")

        imp = pd.Series(model.feature_importances_, index=feats).sort_values(ascending=False)
        print("top features:", ", ".join(f"{k}" for k in imp.head(10).index))

        model.booster_.save_model(os.path.join(a.out_dir, f"move_{mode}.txt"))
        results[mode]["meta"] = {"features": feats, "temperature": T, "eps": eps,
                                 "objective": a.objective}

    with open(os.path.join(a.out_dir, "move_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved models and move_results.json to {a.out_dir}")


if __name__ == "__main__":
    main()
