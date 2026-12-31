"""Cached Stockfish wrapper.

- analyse(): top-N lines at a target depth, cached in SQLite
- add_precomputed(): inject evals computed elsewhere (swappable engine input)
- All scores are from the SIDE-TO-MOVE point of view (centipawns).
"""
import json, os, shutil, sqlite3, threading
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, Union

import chess
import chess.engine

MATE_CP = 100_000


@dataclass
class EngineLine:
    move_uci: str
    move_san: str
    cp: int                 # side-to-move POV, mate mapped to +/-100000
    mate: Optional[int]     # moves to mate (signed) or None
    depth: int
    pv_uci: list


def _board(x: Union[str, chess.Board]) -> chess.Board:
    return x.copy() if isinstance(x, chess.Board) else chess.Board(x)


class StockfishWrapper:
    def __init__(self, path=None, depth=14, multipv=3, threads=1,
                 hash_mb=128, cache_path="sf_cache.sqlite"):
        path = path or os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish")
        if not path:
            root = Path(__file__).resolve().parents[2]
            bundled = root / "engine" / "stockfish"
            candidates = (
                bundled / "stockfish-windows-x86-64-universal.exe",
                bundled / "stockfish",
            )
            path = next((str(candidate) for candidate in candidates if candidate.is_file()), None)
        if not path:
            raise FileNotFoundError("Stockfish not found. Set STOCKFISH_PATH.")
        self.depth, self.multipv = depth, multipv
        self._lock = threading.Lock()
        self._pre = {}
        self._engine = chess.engine.SimpleEngine.popen_uci(path)
        self._engine.configure({"Threads": threads, "Hash": hash_mb})
        self._db = sqlite3.connect(cache_path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)")

    @staticmethod
    def _key(board, depth, multipv):
        return f"{board.epd()}|{depth}|{multipv}"

    def add_precomputed(self, fen: str, lines: list):
        """lines: list of EngineLine or dicts with the same fields."""
        b = chess.Board(fen)
        self._pre[b.epd()] = [l if isinstance(l, EngineLine) else EngineLine(**l) for l in lines]

    def analyse(self, pos, depth=None, multipv=None) -> list:
        board = _board(pos)
        depth, multipv = depth or self.depth, multipv or self.multipv
        if board.is_game_over():
            return []
        if board.epd() in self._pre:
            return self._pre[board.epd()][:multipv]

        k = self._key(board, depth, multipv)
        with self._lock:
            row = self._db.execute("SELECT v FROM cache WHERE k=?", (k,)).fetchone()
            if row:
                return [EngineLine(**d) for d in json.loads(row[0])]

            infos = self._engine.analyse(
                board, chess.engine.Limit(depth=depth), multipv=multipv)
            lines = []
            for info in infos:
                pv = info["pv"]
                sc = info["score"].pov(board.turn)
                lines.append(EngineLine(
                    move_uci=pv[0].uci(),
                    move_san=board.san(pv[0]),
                    cp=sc.score(mate_score=MATE_CP),
                    mate=sc.mate(),
                    depth=info.get("depth", depth),
                    pv_uci=[m.uci() for m in pv],
                ))
            self._db.execute("INSERT OR REPLACE INTO cache VALUES (?,?)",
                             (k, json.dumps([asdict(l) for l in lines])))
            self._db.commit()
            return lines

    def eval_cp(self, pos, depth=None) -> int:
        """Best-line eval, side-to-move POV. Terminal positions handled."""
        board = _board(pos)
        if board.is_checkmate():
            return -MATE_CP
        if board.is_game_over():
            return 0
        return self.analyse(board, depth, multipv=1)[0].cp

    def close(self):
        self._engine.quit()
        self._db.close()

    def __enter__(self): return self
    def __exit__(self, *a): self.close()
