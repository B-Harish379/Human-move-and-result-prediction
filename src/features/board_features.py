"""Position features from python-chess. All 'mover' values are from the
side-to-move's point of view. Reused later by the API, so keep it pure."""
from collections import Counter
import chess

VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def material(board, color):
    return sum(v * len(board.pieces(p, color)) for p, v in VAL.items())


def pawn_stats(board, color):
    mine = list(board.pieces(chess.PAWN, color))
    theirs = list(board.pieces(chess.PAWN, not color))
    files = Counter(chess.square_file(s) for s in mine)
    doubled = sum(c - 1 for c in files.values() if c > 1)
    isolated = sum(1 for s in mine
                   if not files.get(chess.square_file(s) - 1) and not files.get(chess.square_file(s) + 1))
    passed = 0
    for s in mine:
        f, r = chess.square_file(s), chess.square_rank(s)
        ahead = (lambda x: x > r) if color == chess.WHITE else (lambda x: x < r)
        if not any(abs(chess.square_file(t) - f) <= 1 and ahead(chess.square_rank(t)) for t in theirs):
            passed += 1
    return doubled, isolated, passed


def king_danger(board, color):
    """Enemy attacks on the king's zone (king square + adjacent squares)."""
    k = board.king(color)
    if k is None:
        return 0
    zone = [k] + list(board.attacks(k))
    return sum(len(board.attackers(not color, s)) for s in zone)


def phase(board):
    """1.0 = opening (all pieces), 0.0 = bare kings/pawns."""
    pieces = sum(VAL[p] * (len(board.pieces(p, True)) + len(board.pieces(p, False)))
                 for p in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN))
    return min(pieces / 62.0, 1.0)


def mobility(board, color):
    b = board.copy(stack=False)
    if b.turn != color:
        b.turn = color
        b.ep_square = None
    return b.pseudo_legal_moves.count()


def endgame_type(board):
    """0 = not an endgame; 1 pawn, 2 rook, 3 minor-piece, 4 opposite-colour
    bishops, 5 queen, 6 mixed endgame."""
    cnt = lambda pt: len(board.pieces(pt, True)) + len(board.pieces(pt, False))
    np_val = sum(VAL[pt] * cnt(pt) for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN))
    if np_val > 30:
        return 0
    n, bi, r, q = cnt(chess.KNIGHT), cnt(chess.BISHOP), cnt(chess.ROOK), cnt(chess.QUEEN)
    if np_val == 0:
        return 1
    if q == 0 and r == 0:
        wb, bb = list(board.pieces(chess.BISHOP, True)), list(board.pieces(chess.BISHOP, False))
        if n == 0 and len(wb) == 1 and len(bb) == 1 and \
           (chess.square_file(wb[0]) + chess.square_rank(wb[0])) % 2 != \
           (chess.square_file(bb[0]) + chess.square_rank(bb[0])) % 2:
            return 4
        return 3
    if q == 0 and n == 0 and bi == 0:
        return 2
    if r == 0 and n == 0 and bi == 0:
        return 5
    return 6


def history_features(board: chess.Board) -> dict:
    """Needs the move stack: repetition + how forcing the last 4 plies were."""
    b = board.copy()
    forcing = 0
    for _ in range(min(4, len(b.move_stack))):
        m = b.pop()
        forcing += int(b.is_capture(m) or b.gives_check(m))
    return {"is_repetition": int(board.is_repetition(2)), "recent_forcing": forcing}


def position_features(board: chess.Board) -> dict:
    me, opp = board.turn, not board.turn
    d_me, i_me, p_me = pawn_stats(board, me)
    d_op, i_op, p_op = pawn_stats(board, opp)
    return {
        "mat_diff": material(board, me) - material(board, opp),
        "mat_total": material(board, True) + material(board, False),
        "phase": round(phase(board), 3),
        "n_legal": board.legal_moves.count(),
        "in_check": int(board.is_check()),
        "halfmove_clock": board.halfmove_clock,
        "fullmove": board.fullmove_number,
        "pawns_doubled_me": d_me, "pawns_isolated_me": i_me, "pawns_passed_me": p_me,
        "pawns_doubled_op": d_op, "pawns_isolated_op": i_op, "pawns_passed_op": p_op,
        "king_danger_me": king_danger(board, me),
        "king_danger_op": king_danger(board, opp),
        "bishop_pair_me": int(len(board.pieces(chess.BISHOP, me)) >= 2),
        "bishop_pair_op": int(len(board.pieces(chess.BISHOP, opp)) >= 2),
        "mob_me": mobility(board, me),
        "mob_op": mobility(board, opp),
        "endgame_type": endgame_type(board),
    }


def move_features(board: chess.Board, move: chess.Move) -> dict:
    return {
        "is_capture": int(board.is_capture(move)),
        "gives_check": int(board.gives_check(move)),
        "is_promotion": int(move.promotion is not None),
        "is_castle": int(board.is_castling(move)),
        "piece_type": board.piece_type_at(move.from_square),
    }
