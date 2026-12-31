"""Turn candidate-move rows into the final move distribution (>= 1% moves only)."""
from src.models.model_a.model import CHECKPOINTS, MoveModel, add_relative


def load_move_model(mode="aware", directory=CHECKPOINTS):
    return MoveModel.load(mode, directory)


def predict_candidates(df, model, min_prob=0.01):
    """df: candidate rows with the same columns as moves.csv (one row per move, many per pid).
    Returns one row per kept move: its probability among the position's candidates,
    dropped below min_prob and renormalised so each position sums to 100%."""
    df = add_relative(df.copy())
    d = df[[c for c in ("pid", "uci", "san") if c in df.columns]].copy()
    d["prob"] = model.probabilities(df)
    d = d[d["prob"] >= min_prob].copy()
    d["prob"] = d["prob"] / d.groupby("pid")["prob"].transform("sum")
    return d.sort_values(["pid", "prob"], ascending=[True, False]).reset_index(drop=True)
