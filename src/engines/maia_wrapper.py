"""Maia2 wrapper: (FEN, Elo of mover, Elo of opponent) -> move probabilities.

Maia2 = human-like move policy conditioned on rating, plus a win-prob head.
"""
from dataclasses import dataclass
from typing import Optional

import chess

BASELINE_ELO = 2000  # used for Rating-Unaware mode


@dataclass
class MaiaOutput:
    move_probs: dict            # {uci: prob}, legal moves only, sums to 1
    win_prob: float             # side-to-move win prob from Maia2 value head


class MaiaWrapper:
    def __init__(self, model_type="rapid", device="cpu", save_root="src/models/maia2"):
        from maia2 import model, inference  # lazy import: slow
        self._inference = inference
        try:  # weights are stored in src/models/maia2 (run from the project root)
            self._model = model.from_pretrained(type=model_type, device=device, save_root=save_root)
        except TypeError:  # older maia2 versions have no save_root argument
            self._model = model.from_pretrained(type=model_type, device=device)
        self._prepared = inference.prepare()
        self._cache = {}

    def predict(self, fen: str, elo_self: Optional[int] = None,
                elo_oppo: Optional[int] = None) -> MaiaOutput:
        board = chess.Board(fen)
        legal = {m.uci() for m in board.legal_moves}
        if not legal:
            return MaiaOutput({}, 0.0)
        elo_self = elo_self or BASELINE_ELO
        elo_oppo = elo_oppo or BASELINE_ELO
        key = (fen, int(elo_self), int(elo_oppo))
        if key in self._cache:
            return self._cache[key]

        probs, win = self._inference.inference_each(
            self._model, self._prepared, fen, elo_self, elo_oppo)

        # Safety: keep only legal moves and renormalise
        probs = {m: p for m, p in probs.items() if m in legal}
        total = sum(probs.values()) or 1.0
        probs = {m: p / total for m, p in sorted(probs.items(), key=lambda x: -x[1])}
        output = MaiaOutput(probs, float(win))
        if len(self._cache) >= 512:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = output
        return output
