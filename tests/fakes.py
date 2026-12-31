"""Fake Maia2 and Stockfish so the tests run in seconds and need no engine.
The trained LightGBM models are still the real ones."""
import chess

from src.engines.maia_wrapper import MaiaOutput
from src.engines.sf_wrapper import MATE_CP, EngineLine
from src.features.board_features import VAL


class FakeMaia:
    def predict(self, fen, elo_self=None, elo_oppo=None):
        moves = [m.uci() for m in chess.Board(fen).legal_moves]
        if not moves:
            return MaiaOutput({}, 0.0)
        weights = [1.0 / (i + 1) for i in range(len(moves))]
        total = sum(weights)
        probs = {u: w / total for u, w in zip(moves, weights)}
        return MaiaOutput(dict(sorted(probs.items(), key=lambda kv: -kv[1])), 0.5)


class FakeStockfish:
    """Material-count 'engine'. Scores are centipawns from the side to move's view."""

    def __init__(self):
        self.pre = {}

    @staticmethod
    def _cp(board):
        me, opp = board.turn, not board.turn
        mat = lambda c: sum(v * len(board.pieces(p, c)) for p, v in VAL.items())
        return 100 * (mat(me) - mat(opp))

    @staticmethod
    def _board(pos):
        return pos.copy() if isinstance(pos, chess.Board) else chess.Board(pos)

    def analyse(self, pos, depth=None, multipv=None):
        board = self._board(pos)
        if board.is_game_over():
            return []
        if board.epd() in self.pre:
            return self.pre[board.epd()][: multipv or 3]
        scored = []
        for m in board.legal_moves:
            b = board.copy()
            b.push(m)
            scored.append((-self._cp(b), m))
        scored.sort(key=lambda t: -t[0])
        return [EngineLine(m.uci(), board.san(m), int(cp), None, depth or 10, [m.uci()])
                for cp, m in scored[: multipv or 3]]

    def eval_cp(self, pos, depth=None):
        board = self._board(pos)
        if board.is_checkmate():
            return -MATE_CP
        if board.is_game_over():
            return 0
        return self._cp(board)

    def add_precomputed(self, fen, lines):
        self.pre[chess.Board(fen).epd()] = [l if isinstance(l, EngineLine) else EngineLine(**l) for l in lines]

    def close(self):
        pass
