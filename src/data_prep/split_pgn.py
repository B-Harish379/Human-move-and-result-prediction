"""Split a PGN into N files by game, round-robin.

Usage: python split_pgn.py data/filtered_classical_400.pgn 3
Writes data/filtered_classical_400_part1.pgn ... _partN.pgn
"""
import sys

path, n = sys.argv[1], int(sys.argv[2])
base = path[:-4] if path.endswith(".pgn") else path
outs = [open(f"{base}_part{i + 1}.pgn", "w", encoding="utf-8") for i in range(n)]

buf, idx = [], -1
for line in open(path, encoding="utf-8", errors="replace"):
    if line.startswith("[Event "):
        if buf:
            outs[idx % n].write("".join(buf))
            buf = []
        idx += 1
    buf.append(line)
if buf:
    outs[idx % n].write("".join(buf))

for o in outs:
    o.close()
print(f"{idx + 1} games split into {n} files")
