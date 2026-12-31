"""Select a reproducible sample of FIDE-identified classical broadcast PGNs."""
import argparse
import hashlib
import io
import random
import re

import chess.pgn
import zstandard as zstd


def open_pgn(path):
    raw = open(path, "rb")
    reader = zstd.ZstdDecompressor(max_window_size=2**31).stream_reader(raw)
    return io.TextIOWrapper(reader, encoding="utf-8", errors="replace")


def classical_seconds(value):
    """Return the total base seconds for common PGN time-control forms."""
    if not value or value in ("-", "?"):
        return None
    text_minutes = re.findall(r"(\d+)\s*(?:minutes?|mins?)\b", value, re.IGNORECASE)
    if text_minutes:
        return sum(int(minutes) * 60 for minutes in text_minutes)
    total = 0
    for stage in value.split(":"):
        stage = stage.split("+")[0]
        if "/" in stage:
            stage = stage.rsplit("/", 1)[1]
        if not stage.isdigit():
            return None
        total += int(stage)
    return total


def game_key(game):
    h = game.headers
    url = h.get("GameURL") or h.get("Site")
    if url:
        return url
    movetext = " ".join(n.san() for n in game.mainline())
    raw = "|".join((h.get("UTCDate", h.get("Date", "")), h.get("Round", ""),
                    h.get("WhiteFideId", ""), h.get("BlackFideId", ""), movetext))
    return hashlib.sha256(raw.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--max-games", type=int, default=5000)
    ap.add_argument("--min-elo", type=int, default=1400)
    ap.add_argument("--max-elo", type=int, default=2700)
    ap.add_argument("--min-base-seconds", type=int, default=3600)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    chosen, seen = [], set()
    scanned = eligible = 0
    for path in a.inputs:
        with open_pgn(path) as f:
            while game := chess.pgn.read_game(f):
                scanned += 1
                h = game.headers
                if h.get("Result") not in {"1-0", "0-1", "1/2-1/2"}:
                    continue
                if h.get("Variant", "Standard").lower() != "standard":
                    continue
                if not h.get("WhiteFideId", "").isdigit() or not h.get("BlackFideId", "").isdigit():
                    continue
                try:
                    we, be = int(h["WhiteElo"]), int(h["BlackElo"])
                except (KeyError, ValueError):
                    continue
                if not (a.min_elo <= we <= a.max_elo and a.min_elo <= be <= a.max_elo):
                    continue
                seconds = classical_seconds(h.get("TimeControl"))
                if seconds is None or seconds < a.min_base_seconds:
                    continue
                if sum(1 for _ in game.mainline()) < 20:
                    continue
                key = game_key(game)
                if key in seen:
                    continue
                seen.add(key)
                eligible += 1
                # Reservoir sample gives all eligible months equal chance.
                if len(chosen) < a.max_games:
                    chosen.append(game)
                else:
                    j = rng.randrange(eligible)
                    if j < a.max_games:
                        chosen[j] = game
        print(f"scanned {scanned:,}; eligible {eligible:,} through {path}", flush=True)

    rng.shuffle(chosen)
    with open(a.output, "w", encoding="utf-8") as out:
        for game in chosen:
            game.headers["Site"] = "fidebroadcast-" + game_key(game)
            print(game, file=out)
            print(file=out)
    print(f"selected {len(chosen):,} distinct FIDE-identified classical games -> {a.output}")


if __name__ == "__main__":
    main()
