"""Quick stats on a filtered PGN: python check_elo.py data/filtered_classical.pgn"""
import re, sys, statistics as st

path = sys.argv[1] if len(sys.argv) > 1 else "data/filtered_classical.pgn"
text = open(path, encoding="utf-8", errors="replace").read()
w = [int(x) for x in re.findall(r'\[WhiteElo "(\d+)"\]', text)]
b = [int(x) for x in re.findall(r'\[BlackElo "(\d+)"\]', text)]
both = w + b
gaps = [abs(x - y) for x, y in zip(w, b)]

print(f"games: {len(w)}")
print(f"Elo min {min(both)} | median {st.median(both):.0f} | max {max(both)}")
for lo, hi in [(1400, 1600), (1600, 1800), (1800, 2000), (2000, 2200), (2200, 2400), (2400, 2700)]:
    n = sum(1 for e in both if lo <= e < hi)
    print(f"  {lo}-{hi}: {n} players ({n / len(both):.0%})")
print(f"rating gap >= 100: {sum(g >= 100 for g in gaps)} games")
print(f"rating gap >= 200: {sum(g >= 200 for g in gaps)} games")
print(f"median gap: {st.median(gaps):.0f}")
