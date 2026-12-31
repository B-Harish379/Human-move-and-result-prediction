"""Result model in plain percentages: how often is the most likely outcome the right one?

Uses the held-out test split and the saved models.
Run from the chess2 folder:   python -m src.evaluation.result_accuracy
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from src.common.dataset import load_split
from src.common.metrics import paired_bootstrap, sigmoid_probs
from src.models.model_b.model import CHECKPOINTS, Wdl, prepare

MODES = {"aware": "Rating-Aware", "unaware": "Rating-Unaware"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", default="data/classical_v1/positions.csv")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()

    with open(os.path.join(CHECKPOINTS, "result_meta.json")) as f:
        meta = json.load(f)
    _, _, te = load_split(a.positions)
    y = te["result"].to_numpy()
    decisive = y != 1
    d, k = meta["draw_rate_train"], meta["tuned_sigmoid_scale"]

    print(f"\nTest positions: {len(te):,} from {te['game_id'].nunique()} games")
    print(f"Real results: White won {np.mean(y == 0):.1%} | draw {np.mean(y == 1):.1%} | Black won {np.mean(y == 2):.1%}")
    print(f"Guessing 'White wins' every time would be right {np.mean(y == 0):.1%} of the time.\n")

    for mode, name in MODES.items():
        model = Wdl.load(mode)
        X = prepare(te, model.orientation)
        methods = {"Naive sigmoid": sigmoid_probs(X["eval_white"], 400, d),
                   "Tuned sigmoid": sigmoid_probs(X["eval_white"], k, d),
                   "Our model": model.predict(X)}
        print(f"=== {name} ===")
        print(f"{'method':<16}{'most likely outcome right':>27}{'right winner (draws excluded)':>32}")
        correct = {}
        for m, P in methods.items():
            c = (P.argmax(1) == y)
            correct[m] = c.astype(float)
            winner_ok = np.where(P[:, 0] > P[:, 2], 0, 2) == y
            print(f"{m:<16}{c.mean():>27.1%}{winner_ok[decisive].mean():>32.1%}")
        for base in ("Naive sigmoid", "Tuned sigmoid"):
            A = pd.DataFrame({"game_id": te["game_id"].to_numpy(), "v": correct["Our model"]})
            B = pd.DataFrame({"game_id": te["game_id"].to_numpy(), "v": correct[base]})
            pt, lo, hi = paired_bootstrap(A, B, "v", a.boot, 42)
            print(f"  ours minus {base.lower()}: {pt * 100:+.1f} points  [{lo * 100:+.1f}, {hi * 100:+.1f}]")
        P = methods["Our model"]
        print("  when the model is confident:")
        for thr in (0.6, 0.7, 0.8):
            m = P.max(1) >= thr
            if m.sum() >= 30:
                print(f"    top outcome at least {thr:.0%}: {m.mean():.0%} of positions, right {np.mean(P.argmax(1)[m] == y[m]):.1%} of the time")
        print()


if __name__ == "__main__":
    main()
