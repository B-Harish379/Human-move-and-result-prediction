"""Result model: White-view features, calibrated W/D/L model, and a loader."""
import json
import os

import numpy as np
import pandas as pd

CHECKPOINTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")

HIST = ["prev_eval_white", "swing_white", "is_repetition", "recent_forcing"]
BASE = (["eval_white", "mat_diff_white", "sf_gap12", "sf_gap13", "phase", "mat_total", "n_legal",
         "in_check", "halfmove_clock", "fullmove", "endgame_type", "turn_white"] + HIST +
        [f"{n}_{c}" for n in ("pawns_doubled", "pawns_isolated", "pawns_passed",
                              "king_danger", "bishop_pair", "mob") for c in ("w", "b")])
MONO_FEATURES = ("eval_white", "elo_diff_white")


# ----------------------------------------------------------------------------- features
def pick_orientation(df):
    """Is maia_win_prob from the side to move's view ('stm') or already White's ('white')?
    Decided by which version agrees better with Stockfish's eval."""
    t = df["turn_white"].to_numpy() == 1
    ev = np.where(t, 1, -1) * df["sf_best_cp"].to_numpy()
    stm = np.where(t, df["maia_win_prob"], 1 - df["maia_win_prob"])
    white = df["maia_win_prob"].to_numpy()
    c_stm, c_white = np.corrcoef(stm, ev)[0, 1], np.corrcoef(white, ev)[0, 1]
    print(f"Maia win-prob orientation check: corr with White-view eval -> "
          f"side-to-move {c_stm:.3f} | White {c_white:.3f}")
    return "stm" if c_stm >= c_white else "white"


def prepare(df, orient="stm"):
    """White's-point-of-view feature table. The same function must be used when serving."""
    t = df["turn_white"].to_numpy() == 1
    sgn = np.where(t, 1.0, -1.0)
    X = pd.DataFrame(index=df.index)
    X["eval_white"] = sgn * df["sf_best_cp"]
    X["prev_eval_white"] = sgn * df["sf_prev_cp"]
    X["swing_white"] = sgn * df["sf_swing"]
    X["mat_diff_white"] = sgn * df["mat_diff"]
    for src, dst in (("maia_win_prob", "maia_win_white"), ("maia_win_prob_base", "maia_win_white_base")):
        X[dst] = np.where(t, df[src], 1 - df[src]) if orient == "stm" else df[src]
    for n in ("pawns_doubled", "pawns_isolated", "pawns_passed", "king_danger", "bishop_pair", "mob"):
        me, op = df[n + "_me"], df[n + "_op"]
        X[n + "_w"], X[n + "_b"] = np.where(t, me, op), np.where(t, op, me)
    for c in ("sf_gap12", "sf_gap13", "phase", "mat_total", "n_legal", "in_check", "halfmove_clock",
              "fullmove", "endgame_type", "turn_white", "is_repetition", "recent_forcing"):
        X[c] = df[c]
    X["elo_diff_white"] = df["white_elo"] - df["black_elo"]
    X["elo_mean"] = (df["white_elo"] + df["black_elo"]) / 2
    return X


def feature_sets(mode):
    if mode == "aware":
        return BASE + ["maia_win_white", "elo_diff_white", "elo_mean"], BASE + ["maia_win_white", "elo_mean"]
    return BASE + ["maia_win_white_base"], BASE + ["maia_win_white_base"]


class PlattCalibrator:
    """Smooth, monotone calibration: logistic regression on the logit of the model's probability.
    (Isotonic regression gave a staircase with only a few distinct values on our small val set.)"""

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, p, y):
        from sklearn.linear_model import LogisticRegression
        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(self._logit(p), y)
        self.identity = bool(self.lr.coef_[0, 0] <= 0)      # never flip the direction of the model
        return self

    def predict(self, p):
        if self.identity:
            return np.clip(np.asarray(p, float), 0.0, 1.0)
        return self.lr.predict_proba(self._logit(p))[:, 1]


class Wdl:
    """Three calibrated binary models -> (P(White), P(Draw), P(Black)), summing to 1.

    parts[k] = (predict_fn, calibrator) for k in w / d / b, where predict_fn(DataFrame)
    returns the raw probability of that outcome."""

    def __init__(self, feats_wb, feats_d, parts, orientation="stm", top1_bias=None):
        self.feats = {"w": feats_wb, "d": feats_d, "b": feats_wb}
        self.parts, self.orientation = parts, orientation
        self.top1_bias = np.asarray(top1_bias if top1_bias is not None else [0.0, 0.0, 0.0], float)

    def predict(self, X):
        cols = []
        for k in ("w", "d", "b"):
            fn, iso = self.parts[k]
            cols.append(np.clip(iso.predict(fn(X[self.feats[k]])), 1e-4, None))
        P = np.stack(cols, 1)
        P *= np.exp(self.top1_bias)[None, :]
        return P / P.sum(1, keepdims=True)

    @classmethod
    def load(cls, mode, directory=CHECKPOINTS):
        import joblib
        import lightgbm as lgb
        with open(os.path.join(directory, "result_meta.json")) as f:
            meta = json.load(f)
        m = meta["modes"][mode]
        isos = joblib.load(os.path.join(directory, f"result_{mode}_calibrators.joblib"))
        parts = {}
        for k in ("w", "d", "b"):
            booster = lgb.Booster(model_file=os.path.join(directory, f"result_{mode}_{k}.txt"))
            parts[k] = ((lambda X, b=booster: b.predict(X)), isos[k])
        return cls(m["features_white_black"], m["features_draw"], parts,
                   meta["maia_orientation"], m.get("top1_bias", [0.0, 0.0, 0.0]))
