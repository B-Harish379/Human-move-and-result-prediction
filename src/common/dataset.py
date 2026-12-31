"""Loading the CSV tables. The split column is by GAME, so never reshuffle it."""
import pandas as pd


def load_split(path, sort_by=None):
    """Return (train, val, test) DataFrames from moves.csv or positions.csv."""
    df = pd.read_csv(path)
    if sort_by:
        df = df.sort_values(sort_by, kind="stable").reset_index(drop=True)
    return tuple(df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
