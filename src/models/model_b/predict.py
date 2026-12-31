"""Win / Draw / Loss prediction for positions (and the game-over cases the model skips)."""
import pandas as pd

from src.models.model_b.model import CHECKPOINTS, Wdl, prepare


def load_result_model(mode="aware", directory=CHECKPOINTS):
    return Wdl.load(mode, directory)


def predict_wdl(positions, model):
    """positions: DataFrame with the same raw columns as positions.csv (one row per position).
    Returns p_white, p_draw, p_black."""
    P = model.predict(prepare(positions, model.orientation))
    return pd.DataFrame(P, columns=["p_white", "p_draw", "p_black"], index=positions.index)


def terminal_wdl(board):
    """Exact answer for finished positions, so the model never sees them.
    Returns (p_white, p_draw, p_black) or None if the game is not over."""
    out = board.outcome()
    if out is None:
        return None
    if out.winner is None:
        return (0.0, 1.0, 0.0)
    return (1.0, 0.0, 0.0) if out.winner else (0.0, 0.0, 1.0)
