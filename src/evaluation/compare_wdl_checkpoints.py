"""Compare the current and candidate WDL checkpoints on the original held-out set."""
import argparse

import numpy as np
import pandas as pd

from src.common.dataset import load_split
from src.common.metrics import paired_bootstrap, wdl_scores
from src.models.model_b.model import CHECKPOINTS, Wdl, prepare


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", default="data/classical_v1/positions.csv")
    ap.add_argument("--candidate-dir", required=True)
    ap.add_argument("--mode", choices=("aware", "unaware"), default="aware")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()

    _, _, test = load_split(a.positions)
    y = test["result"].to_numpy()
    models = {"current": Wdl.load(a.mode, CHECKPOINTS),
              "candidate": Wdl.load(a.mode, a.candidate_dir)}
    scored = {}
    for name, model in models.items():
        P = model.predict(prepare(test, model.orientation))
        brier, logloss = wdl_scores(P, y)
        hit = (P.argmax(axis=1) == y).astype(float)
        decisive = y != 1
        winner = np.where(P[:, 0] > P[:, 2], 0, 2)
        scored[name] = (P, brier, logloss, hit)
        print(f"{name}: exact W/D/L {hit.mean():.2%}; decisive winner {np.mean(winner[decisive] == y[decisive]):.2%}; "
              f"Brier {brier.mean():.4f}; log-loss {logloss.mean():.4f}")

    print("\nCandidate minus current; lower is better for Brier and log-loss.")
    for label, ix in (("Brier", 1), ("log-loss", 2), ("exact accuracy", 3)):
        col = "v"
        x = pd.DataFrame({"game_id": test.game_id.to_numpy(), col: scored["candidate"][ix]})
        z = pd.DataFrame({"game_id": test.game_id.to_numpy(), col: scored["current"][ix]})
        point, lo, hi = paired_bootstrap(x, z, col, a.boot, 42)
        print(f"{label}: {point:+.4f} [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()
