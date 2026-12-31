"""Merge chunk outputs into one dataset.

Usage: python merge_csv.py data/classical_v1 data/chunk1 data/chunk2 data/chunk3
"""
import os
import sys

import pandas as pd

out, ins = sys.argv[1], sys.argv[2:]
os.makedirs(out, exist_ok=True)

for name in ("positions.csv", "moves.csv"):
    df = pd.concat([pd.read_csv(os.path.join(d, name)) for d in ins], ignore_index=True)
    df.to_csv(os.path.join(out, name), index=False)
    print(name, len(df), "rows")

p = pd.read_csv(os.path.join(out, "positions.csv"))
print(p.split.value_counts().to_string())
print("played_in_cands:", round(p.played_in_cands.mean(), 3),
      "| duplicate pids:", int(p.pid.duplicated().sum()))
