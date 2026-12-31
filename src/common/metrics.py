"""Metrics shared by both models.

Move model  : top-1, top-3, log-loss on candidate rows, game-level bootstrap.
Result model: multiclass Brier, log-loss, sigmoid baselines, calibration error.

Fair treatment of positions where the played move was NOT a candidate (about 3%):
every move model gets the same rule. Candidate probabilities are scaled to sum to
(1 - eps), and the remaining eps is spread evenly over the legal moves that were
not candidates. Those positions count as a miss for top-1 and top-3.
"""
import numpy as np
import pandas as pd


def softmax_by_pid(pid, score, T=1.0):
    s = pd.Series(np.asarray(score, float) / T)
    key = pd.Series(np.asarray(pid))
    e = np.exp(s - s.groupby(key).transform("max"))
    return (e / e.groupby(key).transform("sum")).to_numpy()


def normalize_by_pid(pid, p):
    s = pd.Series(np.asarray(p, float))
    key = pd.Series(np.asarray(pid))
    tot = s.groupby(key).transform("sum").clip(lower=1e-12)
    return (s / tot).to_numpy()


def position_table(df, q, eps):
    """One row per position with top1 / top3 / ll (log-loss of the move played)."""
    d = pd.DataFrame({"pid": df["pid"].to_numpy(), "game_id": df["game_id"].to_numpy(),
                      "label": df["label"].to_numpy(), "n_legal": df["n_legal"].to_numpy(),
                      "q": np.asarray(q, float)})
    d["rk"] = d.groupby("pid")["q"].rank(ascending=False, method="first")
    d["hit1"] = ((d["label"] == 1) & (d["rk"] == 1)).astype(int)
    d["hit3"] = ((d["label"] == 1) & (d["rk"] <= 3)).astype(int)
    d["pq"] = d["q"] * d["label"]
    pos = d.groupby("pid", sort=False).agg(
        game_id=("game_id", "first"), n_legal=("n_legal", "first"), n_cands=("q", "size"),
        top1=("hit1", "max"), top3=("hit3", "max"), hit=("label", "max"), pq=("pq", "max"))
    p_in = np.clip((1 - eps) * pos["pq"].to_numpy(), 1e-12, None)
    p_out = eps / np.maximum(pos["n_legal"].to_numpy() - pos["n_cands"].to_numpy(), 1)
    pos["ll"] = -np.log(np.where(pos["hit"].to_numpy() == 1, p_in, p_out))
    return pos


def summarize(pos):
    return {"top1": float(pos["top1"].mean()), "top3": float(pos["top3"].mean()),
            "logloss": float(pos["ll"].mean())}


def fit_temperature(df, score, eps, lo=0.05, hi=20.0, n=80):
    """Pick T minimising validation log-loss of softmax(score / T) within each position."""
    best_T, best = None, np.inf
    for T in np.exp(np.linspace(np.log(lo), np.log(hi), n)):
        ll = position_table(df, softmax_by_pid(df["pid"], score, T), eps)["ll"].mean()
        if ll < best:
            best_T, best = float(T), ll
    return best_T


def paired_bootstrap(pos_a, pos_b, col, n_boot=1000, seed=0):
    """Mean difference (a - b) of a per-position column, with a 95% interval.
    Games are resampled, not positions, because positions in a game are correlated."""
    g = pd.DataFrame({"game_id": pos_a["game_id"].to_numpy(),
                      "a": pos_a[col].to_numpy(), "b": pos_b[col].to_numpy()})
    g = g.groupby("game_id").agg(a=("a", "sum"), b=("b", "sum"), n=("a", "size"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    n = g["n"].to_numpy()[idx].sum(1)
    diff = g["a"].to_numpy()[idx].sum(1) / n - g["b"].to_numpy()[idx].sum(1) / n
    point = float(pos_a[col].mean() - pos_b[col].mean())
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return point, float(lo), float(hi)


# ------------------------------------------------------------------ result model
def wdl_scores(P, y):
    """Per-row multiclass Brier score and log-loss. P is (n, 3), y holds 0/1/2."""
    brier = ((P - np.eye(3)[y]) ** 2).sum(1)
    ll = -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None))
    return brier, ll


def sigmoid_probs(ev, k, d):
    """Centipawn -> win/draw/loss using a logistic curve with scale k and draw rate d."""
    e = 1 / (1 + 10 ** (-np.asarray(ev, float) / k))
    pw, pb = np.clip(e - d / 2, 0, None), np.clip(1 - e - d / 2, 0, None)
    P = np.stack([pw, np.full_like(pw, d), pb], 1)
    return P / P.sum(1, keepdims=True)


def ece(p, y, bins=10):
    """Expected calibration error with equal-frequency bins."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in np.unique(idx)))
