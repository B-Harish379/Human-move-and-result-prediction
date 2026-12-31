"""PGN -> training tables (two CSVs).

positions.csv : one row per sampled position (for the RESULT model)
moves.csv     : one row per (position, candidate move) (for the MOVE model)

Candidates = Maia2 top-K + Stockfish MultiPV moves (chosen without looking at the
move played, so the label can't leak). positions.csv has played_in_cands = recall.
Split is by GAME (train/val/test = 80/10/10), never by position.

Usage:
  python -m src.data_prep.build_dataset data/filtered_test.pgn -o data/ --positions-per-game 5 --max-games 50
"""
import argparse, csv, hashlib, os, random, time

import chess
import chess.pgn

from src.features.board_features import position_features, move_features, history_features
from src.engines.maia_wrapper import MaiaWrapper, BASELINE_ELO
from src.engines.sf_wrapper import StockfishWrapper

CLIP = 2000
RESULT = {"1-0": 0, "1/2-1/2": 1, "0-1": 2}   # White win / draw / Black win


def clip(x):
    return None if x is None else max(-CLIP, min(CLIP, x))


def split_of(game_id: str) -> str:
    h = int(hashlib.md5(game_id.encode()).hexdigest(), 16) % 10
    return "train" if h < 8 else ("val" if h == 8 else "test")


def ann_cp(node, turn):
    """[%eval] annotation -> centipawns from `turn`'s point of view."""
    if node is None:
        return None
    ev = node.eval()
    return None if ev is None else clip(ev.pov(turn).score(mate_score=100000))


class Writer:
    def __init__(self, path):
        self.f, self.w = open(path, "w", newline="", encoding="utf-8"), None

    def write(self, row):
        if self.w is None:
            self.w = csv.DictWriter(self.f, fieldnames=list(row))
            self.w.writeheader()
        self.w.writerow(row)

    def close(self):
        self.f.close()


def process_position(board, played, ctx, maia, sf, a, pos_w, mov_w):
    fen = board.fen()
    elo_me, elo_op = (ctx["we"], ctx["be"]) if board.turn else (ctx["be"], ctx["we"])
    pid = f'{ctx["gid"]}_{ctx["ply"]}'

    mo = maia.predict(fen, elo_me, elo_op)                    # Rating-Aware Maia2
    mb = maia.predict(fen, BASELINE_ELO, BASELINE_ELO)        # Rating-Unaware Maia2
    lines = sf.analyse(board, depth=a.depth, multipv=a.multipv)
    if not lines or not mo.move_probs:
        return
    sf_by_move = {l.move_uci: (rank + 1, l.cp) for rank, l in enumerate(lines)}
    best_cp = lines[0].cp

    if len(board.move_stack) >= 2:                            # same side to move, 2 plies ago
        prev = board.copy(); prev.pop(); prev.pop()
        sf_prev = sf.eval_cp(prev, a.depth)
    else:                                                     # FEN only: no history
        sf_prev = None

    ranked = list(mo.move_probs.items())
    ranked_b = list(mb.move_probs)
    # Candidates are chosen WITHOUT looking at the played move (no label leakage):
    # Maia2 top-K  +  Stockfish MultiPV moves.
    cand = [u for u, _ in ranked[: a.topk]]
    cand += [l.move_uci for l in lines if l.move_uci not in cand]

    common = {"pid": pid, "game_id": ctx["gid"], "split": ctx["split"], "ply": ctx["ply"],
              "elo_self": elo_me, "elo_oppo": elo_op, "elo_diff": elo_me - elo_op}
    engine = {"sf_best_cp": clip(best_cp),
              "sf_gap12": clip(best_cp - lines[1].cp) if len(lines) > 1 else None,
              "sf_gap13": clip(best_cp - lines[2].cp) if len(lines) > 2 else None,
              "sf_prev_cp": clip(sf_prev), "sf_swing": None if sf_prev is None else clip(best_cp - sf_prev),
              "ann_eval_cp": ctx["ann"],
              "maia_win_prob": round(mo.win_prob, 4),
              "maia_win_prob_base": round(mb.win_prob, 4)}
    shared = {**engine, **position_features(board), **history_features(board)}

    pos_w.write({**common, "fen": fen, "turn_white": int(board.turn),
                 "played_uci": played.uci(), "played_san": board.san(played),
                 "played_in_cands": int(played.uci() in cand),
                 "result": ctx["result"],                       # 0=W win,1=draw,2=B win
                 "white_elo": ctx["we"], "black_elo": ctx["be"], **shared})

    # The result model only needs positions.csv. Skip candidate child-position
    # Stockfish searches when building extra data for WDL training.
    if mov_w is None:
        return

    for uci in cand:
        mv = chess.Move.from_uci(uci)
        if uci in sf_by_move:
            rank, cp = sf_by_move[uci]
        else:
            rank = None
            b2 = board.copy(); b2.push(mv)
            cp = -sf.eval_cp(b2, a.depth)            # back to mover POV
        mov_w.write({**common, "fen": fen, "uci": uci, "san": board.san(mv),
                     "label": int(uci == played.uci()),
                     "maia_prob": round(mo.move_probs.get(uci, 0.0), 5),
                     "maia_rank": next((i + 1 for i, (u, _) in enumerate(ranked) if u == uci), None),
                     "maia_prob_base": round(mb.move_probs.get(uci, 0.0), 5),
                     "maia_rank_base": ranked_b.index(uci) + 1 if uci in ranked_b else None,
                     "sf_cp_after": clip(cp), "sf_rank": rank,
                     "gap_to_best": clip(best_cp - cp),
                     **move_features(board, mv), **shared})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pgn"); ap.add_argument("-o", "--out-dir", default="data")
    ap.add_argument("--positions-per-game", type=int, default=10)
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--min-ply", type=int, default=16)
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--multipv", type=int, default=5)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--maia-type", default="rapid", choices=["rapid", "blitz"])
    ap.add_argument("--positions-only", action="store_true",
                    help="build positions.csv for WDL training without candidate-move evaluations")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    rng = random.Random(a.seed)
    maia = MaiaWrapper(a.maia_type)
    sf = StockfishWrapper(depth=a.depth, multipv=a.multipv,
                          cache_path=os.path.join(a.out_dir, "sf_cache.sqlite"))
    pos_w = Writer(os.path.join(a.out_dir, "positions.csv"))
    mov_w = None if a.positions_only else Writer(os.path.join(a.out_dir, "moves.csv"))

    t0, n_games, n_pos = time.time(), 0, 0
    with open(a.pgn, encoding="utf-8", errors="replace") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None or (a.max_games and n_games >= a.max_games):
                break
            h = game.headers
            if h.get("Result") not in RESULT:
                continue
            try:
                we, be = int(h["WhiteElo"]), int(h["BlackElo"])
            except (KeyError, ValueError):
                continue
            gid = h.get("Site", str(n_games)).rstrip("/").split("/")[-1]
            nodes = list(game.mainline())
            plies = list(range(a.min_ply, len(nodes)))
            chosen = set(rng.sample(plies, min(a.positions_per_game, len(plies))))

            board = game.board()
            for i, node in enumerate(nodes):
                if i in chosen:
                    now = ann_cp(nodes[i - 1] if i > 0 else None, board.turn)
                    before = ann_cp(nodes[i - 3] if i >= 3 else None, board.turn)
                    ctx = {"gid": gid, "split": split_of(gid), "ply": i, "we": we, "be": be,
                           "result": RESULT[h["Result"]], "ann": now,
                           "swing": None if now is None or before is None else now - before}
                    process_position(board, node.move, ctx, maia, sf, a, pos_w, mov_w)
                    n_pos += 1
                board.push(node.move)
            n_games += 1
            if n_games % 10 == 0:
                print(f"{n_games} games | {n_pos} positions | {time.time()-t0:.0f}s", flush=True)

    pos_w.close()
    if mov_w is not None:
        mov_w.close()
    sf.close()
    print(f"Done: {n_games} games, {n_pos} positions -> {a.out_dir}")


if __name__ == "__main__":
    main()
