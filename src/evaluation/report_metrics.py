"""Print the evaluation results saved by training (no retraining needed).

Run from the chess2 folder:  python -m src.evaluation.report_metrics
"""
import json
import os

from src.models.model_a.model import CHECKPOINTS as MOVE_DIR
from src.models.model_b.model import CHECKPOINTS as RESULT_DIR

MODE_NAMES = {"aware": "Rating-Aware", "unaware": "Rating-Unaware"}


def _tag(lo, hi, lower_is_better):
    good = hi < 0 if lower_is_better else lo > 0
    bad = lo > 0 if lower_is_better else hi < 0
    return "better" if good else ("worse" if bad else "not clear")


def main():
    with open(os.path.join(MOVE_DIR, "move_results.json")) as f:
        mv = json.load(f)
    with open(os.path.join(RESULT_DIR, "result_meta.json")) as f:
        rs = json.load(f)

    print("\nHOW TO READ THIS (all numbers come from games the models never trained on)")
    print("  top-1 / top-3 : how often the human's real move was our favourite / in our top three (higher = better)")
    print("  log-loss      : how much probability we gave the real outcome (lower = better)")
    print("  Brier         : squared error of the win/draw/loss probabilities (lower = better; 0.667 = know-nothing)")

    print("\n" + "=" * 74 + "\nMOVE MODEL  (predicting the move a human plays)\n" + "=" * 74)
    for mode, r in mv.items():
        print(f"\n{MODE_NAMES.get(mode, mode)}")
        print(f"  {'model':<22}{'top-1':>9}{'top-3':>9}{'log-loss':>11}")
        for name, s in r["summary"].items():
            print(f"  {name:<22}{s['top1']:>9.1%}{s['top3']:>9.1%}{s['logloss']:>11.3f}")
        print("  ours minus baseline (95% interval from resampling games):")
        for key, (pt, lo, hi) in r["diff"].items():
            base, col = key.split("|")
            lower = col == "ll"
            label = {"top1": "top-1", "top3": "top-3", "ll": "log-loss"}[col]
            unit = f"{pt:+.4f}  [{lo:+.4f}, {hi:+.4f}]"
            print(f"    vs {base:<20}{label:<9}{unit}  {_tag(lo, hi, lower)}")

    print("\n" + "=" * 74 + "\nRESULT MODEL  (win / draw / loss probabilities)\n" + "=" * 74)
    for mode, r in rs["modes"].items():
        print(f"\n{MODE_NAMES.get(mode, mode)}")
        print(f"  {'model':<22}{'Brier':>9}{'log-loss':>11}")
        for name in r["brier"]:
            print(f"  {name:<22}{r['brier'][name]:>9.3f}{r['log_loss'][name]:>11.3f}")
    print(f"\n  tuned sigmoid scale: {rs['tuned_sigmoid_scale']:.0f} cp | draw rate in training data: {rs['draw_rate_train']:.1%}")

    print("\nWHY ACCURACY CANNOT BE NEAR 100%")
    print("  A position has ~30 legal moves and several reasonable ones; equally strong players split between them,")
    print("  so even a perfect model cannot name the exact move most of the time. Random guessing gets ~3%,")
    print("  Stockfish's top move about 40%. Success is beating the baselines with honest probabilities.\n")


if __name__ == "__main__":
    main()
