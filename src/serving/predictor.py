"""Position in -> likely human moves + Win/Draw/Loss odds out.

It reuses the exact feature code that built the training data (process_position),
so what the models see here matches what they learned from.

Run from the chess2 folder:
  python -m src.serving.predictor --fen "<FEN>" --white-elo 1800 --black-elo 1700 --aware
  python -m src.serving.predictor --pgn-file game.pgn --ply 30
"""
import argparse
import io
import os
from types import SimpleNamespace

import chess
import chess.pgn
import pandas as pd

from src.features.board_features import history_features, move_features, position_features
from src.engines.maia_wrapper import BASELINE_ELO, MaiaWrapper
from src.engines.sf_wrapper import StockfishWrapper
from src.models.model_a.predict import load_move_model, predict_candidates
from src.models.model_b.predict import load_result_model, predict_wdl, terminal_wdl

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
POS_TEXT = {"pid", "game_id", "split", "fen", "played_uci", "played_san"}
MOV_TEXT = {"pid", "game_id", "split", "fen", "uci", "san"}


def _numeric(df, text_cols):
    for c in df.columns:
        if c not in text_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _checked(board):
    """Illegal positions (no king, two kings, pawns on the back rank...) get a clear error."""
    ignore = chess.STATUS_BAD_CASTLING_RIGHTS | chess.STATUS_INVALID_EP_SQUARE
    bad = board.status() & ~ignore
    if bad:
        names = [m.name for m in chess.Status if m.value and (bad & m)]
        raise ValueError("Illegal position: " + ", ".join(names).lower().replace("_", " "))
    return board


def board_from_text(text, ply=None):
    """FEN -> (board, 0). PGN -> (board after `ply` half-moves, total half-moves)."""
    text = text.strip()
    if not text:
        raise ValueError("Empty input.")
    if text.split()[0].count("/") == 7:                       # a FEN
        return _checked(chess.Board(text)), 0
    game = chess.pgn.read_game(io.StringIO(text))
    moves = list(game.mainline_moves()) if game else []
    if not moves:
        raise ValueError("Could not read a FEN or a PGN with moves from the input.")
    k = len(moves) if ply is None else max(0, min(int(ply), len(moves)))
    board = game.board()
    for m in moves[:k]:
        board.push(m)
    return _checked(board), len(moves)


def _fmt_eval(v):
    return v if isinstance(v, str) else f"{v:+.2f}"


class Predictor:
    def __init__(self, depth=10, multipv=5, topk=8, display_depth=None, threads=4,
                 cache_path="cache/serve_cache.sqlite", maia=None, sf=None):
        self.args = SimpleNamespace(depth=depth, multipv=multipv, topk=topk)
        self.maia = maia if maia is not None else MaiaWrapper("rapid")
        if sf is None:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            sf = StockfishWrapper(depth=depth, multipv=multipv, threads=threads, cache_path=cache_path)
        self.sf = sf
        self.move_models = {m: load_move_model(m) for m in ("aware", "unaware")}
        self.result_models = {m: load_result_model(m) for m in ("aware", "unaware")}

    def close(self):
        self.sf.close()

    # ---- Build serving features with one engine pass and one candidate pass.
    def _featurize(self, board, white_elo, black_elo, aware):
        we, be = (white_elo, black_elo) if aware else (BASELINE_ELO, BASELINE_ELO)
        ply = 2 * (board.fullmove_number - 1) + (0 if board.turn else 1)
        fen = board.fen()
        elo_me, elo_op = (we, be) if board.turn else (be, we)
        aware_maia = self.maia.predict(fen, elo_me, elo_op)
        base_maia = self.maia.predict(fen, BASELINE_ELO, BASELINE_ELO)
        lines = self.sf.analyse(board, depth=self.args.depth, multipv=self.args.multipv)
        if not lines or not aware_maia.move_probs:
            return None, None, []

        sf_by_move = {line.move_uci: (rank + 1, line.cp) for rank, line in enumerate(lines)}
        best_cp = lines[0].cp
        if len(board.move_stack) >= 2:
            previous = board.copy()
            previous.pop()
            previous.pop()
            sf_prev_cp = self.sf.eval_cp(previous, self.args.depth)
            sf_swing = best_cp - sf_prev_cp
        else:
            sf_prev_cp = sf_swing = None
        shared = {
            "ply": ply,
            "elo_self": elo_me, "elo_oppo": elo_op, "elo_diff": elo_me - elo_op,
            "sf_best_cp": best_cp,
            "sf_gap12": best_cp - lines[1].cp if len(lines) > 1 else None,
            "sf_gap13": best_cp - lines[2].cp if len(lines) > 2 else None,
            "sf_prev_cp": sf_prev_cp, "sf_swing": sf_swing, "ann_eval_cp": None,
            "maia_win_prob": aware_maia.win_prob,
            "maia_win_prob_base": base_maia.win_prob,
            **position_features(board), **history_features(board),
        }
        pos_row = {
            "pid": "live", "game_id": "live", "split": "live", "fen": fen,
            "turn_white": int(board.turn), "played_uci": "", "played_san": "",
            "played_in_cands": 0, "result": 0, "white_elo": we, "black_elo": be,
            **shared,
        }

        ranked = list(aware_maia.move_probs.items())
        ranked_base = list(base_maia.move_probs)
        candidates = [uci for uci, _ in ranked[:self.args.topk]]
        candidates.extend(line.move_uci for line in lines if line.move_uci not in candidates)
        aware_ranks = {uci: i + 1 for i, (uci, _) in enumerate(ranked)}
        base_ranks = {uci: i + 1 for i, uci in enumerate(ranked_base)}
        move_rows = []
        for uci in candidates:
            move = chess.Move.from_uci(uci)
            if uci in sf_by_move:
                sf_rank, cp = sf_by_move[uci]
            else:
                after = board.copy(stack=False)
                after.push(move)
                # Maia suggestions outside Stockfish's top lines get a quick score.
                cp = -self.sf.eval_cp(after, depth=max(2, self.args.depth // 2))
                sf_rank = None
            move_rows.append({
                "pid": "live", "game_id": "live", "split": "live", "fen": fen,
                "uci": uci, "san": board.san(move), "label": 0,
                "maia_prob": aware_maia.move_probs.get(uci, 0.0),
                "maia_rank": aware_ranks.get(uci),
                "maia_prob_base": base_maia.move_probs.get(uci, 0.0),
                "maia_rank_base": base_ranks.get(uci),
                "sf_cp_after": cp, "sf_rank": sf_rank,
                "gap_to_best": best_cp - cp,
                **move_features(board, move), **shared,
            })
        pos = _numeric(pd.DataFrame([pos_row]), POS_TEXT)
        mov = _numeric(pd.DataFrame(move_rows), MOV_TEXT)
        return pos, mov, lines

    def _wdl(self, pos, mode):
        r = predict_wdl(pos, self.result_models[mode]).iloc[0]
        return {"white": float(r["p_white"]), "draw": float(r["p_draw"]), "black": float(r["p_black"])}

    def analyze(self, board, white_elo=None, black_elo=None, rating_aware=False):
        aware = bool(rating_aware)
        mode = "aware" if aware else "unaware"
        white_elo, black_elo = int(white_elo or 1800), int(black_elo or 1800)
        out = {"fen": board.fen(), "mode": mode, "white_elo": white_elo, "black_elo": black_elo,
               "to_move": "White" if board.turn else "Black",
               "terminal": False, "wdl": None, "engine_lines": [], "candidates": []}

        t = terminal_wdl(board)
        if t is not None:
            out["terminal"] = True
            out["wdl"] = dict(zip(("white", "draw", "black"), t))
            return out

        pos, mov, lines = self._featurize(board, white_elo, black_elo, aware)
        if pos is None:
            return out
        out["wdl"] = self._wdl(pos, mode)

        for line in lines[:3]:
            if line.mate is not None:
                white_good = (line.mate > 0) == bool(board.turn)
                ev = f"{'+' if white_good else '-'}M{abs(line.mate)}"
            else:
                ev = (line.cp if board.turn else -line.cp) / 100
            b, san = board.copy(), []
            for u in line.pv_uci[:6]:
                m = chess.Move.from_uci(u)
                san.append(b.san(m))
                b.push(m)
            out["engine_lines"].append({"san": line.move_san, "eval_white": ev,
                                        "depth": line.depth, "pv": " ".join(san)})

        kept = predict_candidates(mov, self.move_models[mode], min_prob=0.01)
        cp_after = mov.drop_duplicates("uci").set_index("uci")["sf_cp_after"]
        for r in kept.itertuples(index=False):
            cp = float(cp_after[r.uci])
            out["candidates"].append({
                "san": r.san, "uci": r.uci, "play_pct": 100 * float(r.prob),
                "eval_white": (cp if board.turn else -cp) / 100})
        if board.legal_moves.count() == 1 and out["candidates"]:
            out["forced_move"] = True
        return out


def print_report(res):
    mode = ("Rating-Aware (White %d, Black %d)" % (res["white_elo"], res["black_elo"])
            if res["mode"] == "aware" else "Rating-Unaware (equal strong-human baseline)")
    print("\n" + "=" * 72)
    print(f"Position : {res['fen']}")
    print(f"To move  : {res['to_move']}    Mode: {mode}")
    w = res["wdl"]
    print(f"\nResult odds now:  White {w['white']:.1%}   Draw {w['draw']:.1%}   Black {w['black']:.1%}")
    if res.get("forced_move"):
        print("(Only one legal move, so these are the odds after that forced move.)")
    if res["terminal"]:
        print("(The game is over in this position.)")
        return
    if res["engine_lines"]:
        print(f"\nStockfish (depth {res['engine_lines'][0]['depth']}), eval from White's view:")
        for i, l in enumerate(res["engine_lines"], 1):
            print(f"  {i}. {l['san']:<7} {_fmt_eval(l['eval_white']):>7}   {l['pv']}")
    print("\nMost likely human moves (>= 1%), with the result odds AFTER each move:")
    print(f"  {'Move':<8}{'Play %':>8}{'Eval(W)':>9}{'White':>8}{'Draw':>8}{'Black':>8}")
    for c in res["candidates"]:
        print(f"  {c['san']:<8}{c['play_pct']:>7.1f}%{_fmt_eval(c['eval_white']):>9}"
              f"{c['white']:>8.1%}{c['draw']:>8.1%}{c['black']:>8.1%}")
    print("=" * 72)


def main():
    ap = argparse.ArgumentParser(description="Predict human moves and W/D/L odds for a position.")
    ap.add_argument("--fen", default=START_FEN)
    ap.add_argument("--pgn-file", help="read a PGN file instead of a FEN")
    ap.add_argument("--ply", type=int, help="with a PGN: stop after this many half-moves")
    ap.add_argument("--white-elo", type=int, default=1800)
    ap.add_argument("--black-elo", type=int, default=1800)
    ap.add_argument("--aware", action="store_true", help="Rating-Aware mode (use the Elos)")
    ap.add_argument("--both", action="store_true", help="show Rating-Unaware and Rating-Aware together")
    a = ap.parse_args()

    text = open(a.pgn_file, encoding="utf-8").read() if a.pgn_file else a.fen
    try:
        board, _ = board_from_text(text, a.ply)
    except ValueError as e:
        raise SystemExit(f"Input problem: {e}")

    print("Loading models and engines (first time takes a few seconds)...")
    p = Predictor()
    try:
        for aware in ([False, True] if a.both else [a.aware]):
            print_report(p.analyze(board, a.white_elo, a.black_elo, aware))
    finally:
        p.close()


if __name__ == "__main__":
    main()
