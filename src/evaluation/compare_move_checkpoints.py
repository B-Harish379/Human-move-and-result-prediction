"""Compare move-model checkpoints on the original held-out games."""
import argparse

from src.common.dataset import load_split
from src.common.metrics import paired_bootstrap, position_table, summarize
from src.models.model_a.model import CHECKPOINTS, MoveModel, add_relative


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moves", default="data/classical_v1/moves.csv")
    ap.add_argument("--candidate-dir", required=True)
    ap.add_argument("--mode", choices=("aware", "unaware"), default="aware")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()

    _, _, test = load_split(a.moves, sort_by="pid")
    test = add_relative(test)
    models = {"current": MoveModel.load(a.mode, CHECKPOINTS),
              "candidate": MoveModel.load(a.mode, a.candidate_dir)}
    positions = {}
    for name, model in models.items():
        positions[name] = position_table(test, model.probabilities(test), model.eps)
        scores = summarize(positions[name])
        print(f"{name}: top-1 {scores['top1']:.2%}; top-3 {scores['top3']:.2%}; "
              f"log-loss {scores['logloss']:.4f}")

    print("\nCandidate minus current; positive is better for top-1/top-3, lower for log-loss.")
    for metric in ("top1", "top3", "ll"):
        point, low, high = paired_bootstrap(positions["candidate"], positions["current"],
                                            metric, a.boot, 42)
        label = "log-loss" if metric == "ll" else metric
        print(f"{label}: {point:+.4f} [{low:+.4f}, {high:+.4f}]")


if __name__ == "__main__":
    main()
