"""Human move model: feature lists and a loader for the saved LightGBM models."""
import json
import os

from src.common.metrics import softmax_by_pid

CHECKPOINTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")

COMMON = ["ply", "n_cands", "sf_cp_after", "sf_rank", "gap_to_best",
          "is_capture", "gives_check", "is_promotion", "is_castle", "piece_type",
          "sf_best_cp", "sf_gap12", "sf_gap13", "sf_prev_cp", "sf_swing",
          "mat_diff", "mat_total", "phase", "n_legal", "in_check", "halfmove_clock", "fullmove",
          "pawns_doubled_me", "pawns_isolated_me", "pawns_passed_me",
          "pawns_doubled_op", "pawns_isolated_op", "pawns_passed_op",
          "king_danger_me", "king_danger_op", "bishop_pair_me", "bishop_pair_op",
          "mob_me", "mob_op", "endgame_type", "is_repetition", "recent_forcing"]
AWARE = ["maia_prob", "maia_rank", "maia_prob_rel", "maia_prob_norm", "maia_win_prob",
         "elo_self", "elo_oppo", "elo_diff"]
UNAWARE = ["maia_prob_base", "maia_rank_base", "maia_prob_base_rel", "maia_prob_base_norm",
           "maia_win_prob_base"]


def features_for(mode):
    return COMMON + (AWARE if mode == "aware" else UNAWARE)


def add_relative(df):
    """Within-position features. Needs columns pid, label (or any column), maia_prob(_base)."""
    g = df.groupby("pid")
    df["n_cands"] = g["maia_prob"].transform("size")
    for c in ("maia_prob", "maia_prob_base"):
        df[c + "_rel"] = df[c] / g[c].transform("max").clip(lower=1e-9)
        df[c + "_norm"] = df[c] / g[c].transform("sum").clip(lower=1e-9)
    return df


class MoveModel:
    """Scores candidate moves; probabilities are a softmax within each position."""

    def __init__(self, booster, features, temperature, eps):
        self.booster, self.features = booster, features
        self.temperature, self.eps = temperature, eps   # eps = mass kept for non-candidate moves

    @classmethod
    def load(cls, mode, directory=CHECKPOINTS):
        import lightgbm as lgb
        with open(os.path.join(directory, "move_results.json")) as f:
            meta = json.load(f)[mode]["meta"]
        booster = lgb.Booster(model_file=os.path.join(directory, f"move_{mode}.txt"))
        return cls(booster, meta["features"], meta["temperature"], meta["eps"])

    def scores(self, df):
        return self.booster.predict(df[self.features], raw_score=True)

    def probabilities(self, df):
        return softmax_by_pid(df["pid"], self.scores(df), self.temperature)
