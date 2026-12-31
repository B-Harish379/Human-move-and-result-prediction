"""Health check for the merged dataset.

Usage: python check_data.py data/classical_v1
"""
import sys

import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else "data/classical_v1"
p = pd.read_csv(f"{d}/positions.csv")
m = pd.read_csv(f"{d}/moves.csv")

print("positions:", len(p), "| moves:", len(m), "| moves per position:", round(len(m) / len(p), 1))
print("\nPositions per split:\n", p.split.value_counts().to_string())
print("\nGames per split:\n", p.groupby("split").game_id.nunique().to_string())
print("\nResult share per split (0=White, 1=draw, 2=Black):")
print(p.groupby("split").result.value_counts(normalize=True).round(3).unstack().to_string())

print("\nDuplicate pids:", int(p.pid.duplicated().sum()))
print("Games in more than one split (must be 0):",
      int((p.groupby("game_id").split.nunique() > 1).sum()))
print("played_in_cands:", round(p.played_in_cands.mean(), 3))

pos_per_pid = m.groupby("pid").label.sum()
print("Positions with exactly one label=1:", round((pos_per_pid == 1).mean(), 3),
      "| none:", round((pos_per_pid == 0).mean(), 3), "| more than one:", int((pos_per_pid > 1).sum()))

print("\nMissing values (share of rows), columns above 1% only:")
miss = p.isna().mean().round(3)
print(miss[miss > 0.01].to_string() or "none")
print("\nElo range:", int(min(p.white_elo.min(), p.black_elo.min())), "-",
      int(max(p.white_elo.max(), p.black_elo.max())))
