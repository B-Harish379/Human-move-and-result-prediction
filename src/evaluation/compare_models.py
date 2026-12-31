"""Evaluation suite: recompute every acceptance criterion from the SAVED models.

Uses only the held-out test split. Nothing is retrained.
Run from the chess2 folder:   python -m src.evaluation.compare_models
Writes:                       results/evaluation_report.md
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from src.common.dataset import load_split
from src.common.metrics import (fit_temperature, normalize_by_pid, paired_bootstrap, position_table,
                                sigmoid_probs, softmax_by_pid, summarize, wdl_scores)
from src.models.model_a.model import MoveModel, add_relative
from src.models.model_a.predict import predict_candidates
from src.models.model_b.model import CHECKPOINTS as RESULT_DIR
from src.models.model_b.model import Wdl, prepare

MODES = {"aware": "Rating-Aware", "unaware": "Rating-Unaware"}


def _tag(lo, hi, lower_is_better):
    if (hi < 0) if lower_is_better else (lo > 0):
        return "better"
    return "worse" if ((lo > 0) if lower_is_better else (hi < 0)) else "not clear"


def move_section(path, boot, seed, out, checks):
    _, va, te = (add_relative(d) for d in load_split(path, sort_by="pid")[:3])
    n = te["pid"].nunique()
    checks.append((f"Move test set has at least 5,000 positions ({n:,} positions, {te['game_id'].nunique()} games)", n >= 5000))
    out.append("## Move prediction model\n")
    for mode, name in MODES.items():
        mm = MoveModel.load(mode)
        eps = mm.eps
        maia_col = "maia_prob" if mode == "aware" else "maia_prob_base"
        tau = fit_temperature(va, va["sf_cp_after"].to_numpy(), eps, lo=5, hi=500)
        q = {"Stockfish top move": softmax_by_pid(te["pid"], te["sf_cp_after"], tau),
             "Raw Maia2 policy": normalize_by_pid(te["pid"], te[maia_col]),
             "Our model": mm.probabilities(te)}
        pos = {k: position_table(te, v, eps) for k, v in q.items()}
        out += [f"### {name}\n", "| Model | Top-1 | Top-3 | Log-loss |", "|---|---|---|---|"]
        for k, p in pos.items():
            s = summarize(p)
            out.append(f"| {k} | {s['top1']:.1%} | {s['top3']:.1%} | {s['logloss']:.3f} |")
        out += ["", "Our model minus baseline (95% interval from resampling whole games):\n",
                "| Baseline | Top-1 | Top-3 | Log-loss |", "|---|---|---|---|"]
        for base in ("Stockfish top move", "Raw Maia2 policy"):
            cells, ok_all = [], True
            for col, lower in (("top1", False), ("top3", False), ("ll", True)):
                pt, lo, hi = paired_bootstrap(pos["Our model"], pos[base], col, boot, seed)
                t = _tag(lo, hi, lower)
                ok_all &= t == "better"
                cells.append(f"{pt:+.4f} [{lo:+.4f}, {hi:+.4f}] {t}")
            out.append(f"| {base} | " + " | ".join(cells) + " |")
            checks.append((f"Move model ({name}) beats {base} on top-1, top-3 and log-loss", ok_all))
        kept = predict_candidates(te, mm, min_prob=0.01)
        sums = kept.groupby("pid")["prob"].sum()
        ok = bool(kept["prob"].min() >= 0.01 and np.allclose(sums, 1.0))
        checks.append((f"Move model ({name}): only moves with at least 1% are kept and each position sums to 100%", ok))
        out.append(f"\nMoves kept at 1% or more: {len(kept) / n:.2f} per position on average.\n")


def result_section(path, meta, boot, seed, out, checks):
    _, _, te = load_split(path)
    y = te["result"].to_numpy()
    d_rate, k = meta["draw_rate_train"], meta["tuned_sigmoid_scale"]
    out.append("## Result prediction model (win / draw / loss)\n")
    for mode, name in MODES.items():
        model = Wdl.load(mode)
        X = prepare(te, model.orientation)
        P = model.predict(X)
        allP = {"Naive sigmoid (scale 400)": sigmoid_probs(X["eval_white"], 400, d_rate),
                f"Tuned sigmoid (scale {k:.0f})": sigmoid_probs(X["eval_white"], k, d_rate),
                "Our model": P}
        sc = {n: wdl_scores(v, y) for n, v in allP.items()}
        gap = (te["white_elo"] - te["black_elo"]).abs().to_numpy()
        slices = {"All test positions": np.ones(len(te), bool),
                  "Endgames": (X["endgame_type"] > 0).to_numpy(),
                  "Balanced positions (|eval| <= 0.5)": (X["eval_white"].abs() <= 50).to_numpy(),
                  "Rating gap of 200 or more": gap >= 200,
                  "Both players rated 2000+": (np.minimum(te["white_elo"], te["black_elo"]) >= 2000).to_numpy()}
        out += [f"### {name}\n", "| Slice | n | Metric | Naive | Tuned | Ours | Ours minus naive | Ours minus tuned |",
                "|---|---|---|---|---|---|---|---|"]
        for sname, mask in slices.items():
            if mask.sum() < 50:
                continue
            for j, metric in enumerate(("Brier", "Log-loss")):
                g = te["game_id"][mask].to_numpy()
                ours = pd.DataFrame({"game_id": g, "v": sc["Our model"][j][mask]})
                cells = []
                for base in list(allP)[:2]:
                    b = pd.DataFrame({"game_id": g, "v": sc[base][j][mask]})
                    pt, lo, hi = paired_bootstrap(ours, b, "v", boot, seed)
                    t = _tag(lo, hi, True)
                    cells.append(f"{pt:+.4f} [{lo:+.4f}, {hi:+.4f}] {t}")
                    if sname == "All test positions" and base.startswith("Naive"):
                        checks.append((f"Result model ({name}) beats the naive sigmoid on {metric} overall", t == "better"))
                vals = [f"{sc[n][j][mask].mean():.4f}" for n in allP]
                out.append(f"| {sname} | {int(mask.sum()):,} | {metric} | " + " | ".join(vals + cells) + " |")
        out += ["", "Calibration on the test split (mean predicted vs observed):\n",
                "| Outcome | Predicted | Observed |", "|---|---|---|"]
        for i, nm in enumerate(("White win", "Draw", "Black win")):
            out.append(f"| {nm} | {P[:, i].mean():.1%} | {(y == i).mean():.1%} |")
        out.append("")
        if mode == "aware":
            Xs = X.copy()
            Xs["elo_diff_white"] += 200                      # White +200 stronger, same average rating
            P2 = model.predict(Xs)
            vw, vb = int((P2[:, 0] < P[:, 0] - 1e-9).sum()), int((P2[:, 2] > P[:, 2] + 1e-9).sum())
            checks.append((f"Rating-Aware +200 Elo rule on all {len(te):,} test positions "
                           f"(P(White) fell {vw} times, P(Black) rose {vb} times)", vw == 0 and vb == 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moves", default="data/classical_v1/moves.csv")
    ap.add_argument("--positions", default="data/classical_v1/positions.csv")
    ap.add_argument("--out", default="results/evaluation_report.md")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    with open(os.path.join(RESULT_DIR, "result_meta.json")) as f:
        meta = json.load(f)
    out, checks = ["# Evaluation report", "",
                   "Every number below is computed on the held-out test split (games never used for training "
                   "or tuning) from the saved models, with 95% intervals from resampling whole games.", ""], []
    move_section(a.moves, a.boot, a.seed, out, checks)
    result_section(a.positions, meta, a.boot, a.seed, out, checks)

    out += ["## Acceptance checks", "", "| Check | Result |", "|---|---|"]
    out += [f"| {n} | {'PASS' if ok else 'FAIL'} |" for n, ok in checks]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out[-(len(checks) + 4):]))
    print(f"\nFull report written to {a.out}")


if __name__ == "__main__":
    main()
