"""API tests (fake engines, real trained models)."""
import pytest

fastapi_testclient = pytest.importorskip("fastapi.testclient")

MIDDLE = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"


@pytest.fixture(scope="module")
def client(predictor):
    from src.api.main import create_app
    return fastapi_testclient.TestClient(create_app(predictor))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_fen(client):
    r = client.post("/predict", json={"fen": MIDDLE, "white_elo": 1800, "black_elo": 1700, "rating_aware": True})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "aware" and body["to_move"] == "White"
    assert body["input"]["type"] == "fen"
    assert body["candidates"] and sum(body["wdl"].values()) == pytest.approx(1.0)


def test_predict_pgn_with_ply(client):
    pgn = "1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6"
    r = client.post("/predict", json={"pgn": pgn, "ply": 4})
    assert r.status_code == 200
    assert r.json()["input"] == {"type": "pgn", "total_plies": 6, "ply_used": 4}


@pytest.mark.parametrize("payload", [{"fen": "banana"}, {"fen": "8/8/8/8/8/8/8/8 w - - 0 1"}, {"pgn": "hello"}])
def test_bad_positions_give_400_with_a_message(client, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 400 and r.json()["detail"]


@pytest.mark.parametrize("payload", [{}, {"fen": MIDDLE, "pgn": "1. e4"}, {"fen": MIDDLE, "white_elo": 50}])
def test_invalid_requests_give_422(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_precomputed_stockfish_evals_are_used(client):
    fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    line = {"move_uci": "f1b5", "move_san": "Bb5", "cp": 555, "depth": 20, "pv_uci": ["f1b5"]}
    r = client.post("/predict", json={"fen": fen, "precomputed_evals": [{"fen": fen, "lines": [line]}]})
    assert r.status_code == 200
    top = r.json()["engine_lines"][0]
    assert top["san"] == "Bb5" and top["eval_white"] == pytest.approx(5.55)
