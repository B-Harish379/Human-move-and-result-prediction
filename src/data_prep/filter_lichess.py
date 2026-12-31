"""Stream a Lichess .pgn.zst dump and keep only the games we want.

Keeps: Rated Rapid/Classical (change with --modes), both players >= MIN_ELO, with [%eval] annotations.
Works on raw text blocks (no full PGN parsing), so it is fast on huge files.

Usage:
  python filter_lichess.py lichess_db_standard_rated_2024-01.pgn.zst \
      -o data/filtered.pgn --min-elo 1800 --max-games 50000
"""
import argparse, io, os, re

import zstandard as zstd

ELO_RE = re.compile(r'\[(?:White|Black)Elo "(\d+)"\]')


def open_text(path):
    if path.endswith(".zst"):
        raw = open(path, "rb")
        reader = zstd.ZstdDecompressor(max_window_size=2**31).stream_reader(raw)
        return io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def game_blocks(f):
    buf = []
    for line in f:
        if line.startswith("[Event ") and buf:
            yield "".join(buf)
            buf = []
        buf.append(line)
    if buf:
        yield "".join(buf)


def keep(block, min_elo, require_eval=True, modes=("Rapid", "Classical"), max_elo=10000):
    first = block[: block.find("\n")]
    if not any(f"Rated {m}" in first for m in modes):
        return False
    if require_eval and "[%eval" not in block:
        return False
    elos = ELO_RE.findall(block)
    return len(elos) == 2 and all(min_elo <= int(e) <= max_elo for e in elos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("-o", "--output", default="data/filtered.pgn")
    ap.add_argument("--min-elo", type=int, default=1800)
    ap.add_argument("--max-elo", type=int, default=10000)
    ap.add_argument("--max-games", type=int, default=50000)
    ap.add_argument("--no-eval-required", action="store_true")
    ap.add_argument("--modes", nargs="+", default=["Rapid", "Classical"],
                    help="time controls to keep, e.g. --modes Rapid Classical Blitz")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    seen = kept = 0
    with open_text(a.input) as f, open(a.output, "w", encoding="utf-8") as out:
        try:
            for block in game_blocks(f):
                seen += 1
                if keep(block, a.min_elo, not a.no_eval_required, a.modes, a.max_elo):
                    out.write(block if block.endswith("\n\n") else block + "\n")
                    kept += 1
                    if kept >= a.max_games:
                        break
                if seen % 500_000 == 0:
                    print(f"scanned {seen:,} | kept {kept:,}", flush=True)
        except zstd.ZstdError as exc:
            # A byte-range sample intentionally ends mid-frame; keep all complete
            # games decoded before the cut and report the truncated tail.
            print(f"Stopped at truncated zstd tail after {seen:,} games: {exc}", flush=True)
    print(f"Done. scanned {seen:,} | kept {kept:,} -> {a.output}")


if __name__ == "__main__":
    main()
