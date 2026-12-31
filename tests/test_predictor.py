"""Acceptance tests for the move + result pipeline (fake engines, real trained models)."""
import chess
import pytest

from src.models.model_b.predict import predict_wdl
from src.serving.predictor import board_from_text

MIDDLE = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
ENDGAME = "8/5pk1/6p1/8/8/6P1/5PK1/8 w - - 0 1"
SICILIAN = "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 1 5"
POSITIONS = [chess.STARTING_FEN, MIDDLE, ENDGAME, SICILIAN]


@pytest.mark.parametrize("fen", POSITIONS)
@pytest.mark.parametrize("aware", [True, False])
def test_candidates_form_a_valid_distribution(predictor, fen, aware):
    board = chess.Board(fen)
    res = predictor.analyze(board, 1800, 1700, rating_aware=aware)
    cands = res["candidates"]
    assert cands, "at least one candidate move expected"
    assert sum(c["play_pct"] for c in cands) == pytest.approx(100.0)
    for c in cands:
        assert c["play_pct"] >= 1.0 - 1e-9                       # the 1% threshold
        assert chess.Move.from_uci(c["uci"]) in board.legal_moves  # every move is legal
        board.parse_san(c["san"])                                  # and its SAN parses
        assert c["white"] + c["draw"] + c["black"] == pytest.approx(1.0)
    assert sum(res["wdl"].values()) == pytest.approx(1.0)


def test_single_legal_move(predictor):
    res = predictor.analyze(chess.Board("7k/8/8/8/8/8/6q1/7K w - - 0 1"), 1800, 1800, False)
    assert len(res["candidates"]) == 1
    assert res["candidates"][0]["play_pct"] == pytest.approx(100.0)
    assert res["forced_move"] is True
    assert res["wdl"]["draw"] == pytest.approx(1.0)               # the forced capture leaves bare kings


def test_checkmate_is_exact(predictor):
    res = predictor.analyze(chess.Board("R5k1/5ppp/8/8/8/8/8/6K1 b - - 0 1"))
    assert res["terminal"] and res["wdl"] == {"white": 1.0, "draw": 0.0, "black": 0.0}
    assert res["candidates"] == []


def test_stalemate_is_a_draw(predictor):
    res = predictor.analyze(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"))
    assert res["terminal"] and res["wdl"]["draw"] == 1.0


def test_insufficient_material_is_a_draw(predictor):
    res = predictor.analyze(chess.Board("8/8/8/4k3/8/8/4K3/8 w - - 0 1"))
    assert res["terminal"] and res["wdl"]["draw"] == 1.0


@pytest.mark.parametrize("fen", POSITIONS)
@pytest.mark.parametrize("base_elo", [1500, 1900, 2300])
def test_plus_200_elo_rule(predictor, fen, base_elo):
    """White +200 Elo on an equal position must not lower P(White win) or raise P(Black win)."""
    model = predictor.result_models["aware"]
    pos, _ = predictor._featurize(chess.Board(fen), base_elo, base_elo, True)
    before = predict_wdl(pos, model).iloc[0]
    stronger = pos.copy()
    stronger["white_elo"] += 100
    stronger["black_elo"] -= 100                                   # rating gap +200, same average
    after = predict_wdl(stronger, model).iloc[0]
    assert after["p_white"] >= before["p_white"] - 1e-9
    assert after["p_black"] <= before["p_black"] + 1e-9


def test_rating_toggle_changes_the_odds(predictor):
    board = chess.Board(MIDDLE)
    aware = predictor.analyze(board, 2200, 1500, True)["wdl"]
    unaware = predictor.analyze(board, 2200, 1500, False)["wdl"]
    assert aware["white"] != pytest.approx(unaware["white"], abs=1e-4)


def test_pgn_gives_history_features_and_fen_does_not(predictor):
    board, total = board_from_text("1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6")
    assert total == 6 and len(board.move_stack) == 6
    with_history, _ = predictor._featurize(board, 1800, 1800, True)
    assert with_history["sf_prev_cp"].notna().all()
    fen_only, _ = predictor._featurize(chess.Board(board.fen()), 1800, 1800, True)
    assert fen_only["sf_prev_cp"].isna().all()


def test_pgn_stepping():
    board, total = board_from_text("1. e4 e5 2. Nf3 Nc6", ply=3)
    assert total == 4 and len(board.move_stack) == 3


@pytest.mark.parametrize("bad", ["", "banana", "8/8/8/8/8/8/8/8 w - - 0 1",
                                 "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR/8 w KQkq - 0 1"])
def test_messy_input_raises_a_clean_error(bad):
    with pytest.raises(ValueError):
        board_from_text(bad)
