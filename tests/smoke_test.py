"""Run from the project root: python -m tests.smoke_test"""
import chess
from src.engines.sf_wrapper import StockfishWrapper
from src.engines.maia_wrapper import MaiaWrapper

FEN = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
board = chess.Board(FEN)

maia = MaiaWrapper()
out = maia.predict(FEN, 1600, 1600)
print("Maia2 top 5:")
for uci, p in list(out.move_probs.items())[:5]:
    print(f"  {board.san(chess.Move.from_uci(uci)):6} {p:6.1%}")
print(f"Maia2 win prob (side to move): {out.win_prob:.1%}")

with StockfishWrapper(depth=12, multipv=3) as sf:
    print("Stockfish:")
    for l in sf.analyse(FEN):
        print(f"  {l.move_san:6} {l.cp:+5d} cp (depth {l.depth})")
    sf.analyse(FEN)  # second call should be instant (cache hit)
print("OK")
