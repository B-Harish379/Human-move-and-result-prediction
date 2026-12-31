"""FastAPI service: human move probabilities + Win/Draw/Loss odds for a position.

Run from the chess2 folder:
    uvicorn src.api.main:app --port 8000
then open http://127.0.0.1:8000/docs to try it in the browser.
"""
import threading
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from src.serving.predictor import Predictor, board_from_text


class EngineLineIn(BaseModel):
    move_uci: str
    move_san: str
    cp: int = Field(description="centipawns from the side to move's point of view")
    mate: Optional[int] = None
    depth: int = 10
    pv_uci: List[str] = []


class PrecomputedEval(BaseModel):
    fen: str
    lines: List[EngineLineIn]


class PredictRequest(BaseModel):
    fen: Optional[str] = Field(None, description="A FEN string. Give either fen or pgn.")
    pgn: Optional[str] = Field(None, description="A PGN (headers optional). Give either fen or pgn.")
    ply: Optional[int] = Field(None, ge=0, description="With a PGN: stop after this many half-moves.")
    white_elo: Optional[int] = Field(None, ge=400, le=3500)
    black_elo: Optional[int] = Field(None, ge=400, le=3500)
    rating_aware: bool = Field(False, description="Use the Elos (Rating-Aware) or the equal strong-human baseline.")
    precomputed_evals: List[PrecomputedEval] = Field(
        [], description="Optional Stockfish results you already have; they are used instead of running Stockfish.")

    @model_validator(mode="after")
    def _exactly_one_input(self):
        if (self.fen is None) == (self.pgn is None):
            raise ValueError("Provide exactly one of 'fen' or 'pgn'.")
        return self


def create_app(predictor=None):
    state = {"predictor": predictor}
    lock = threading.Lock()                      # one analysis at a time (engines are not thread-safe)

    @asynccontextmanager
    async def lifespan(app):
        if state["predictor"] is None:
            state["predictor"] = Predictor()
            owned = True
        else:
            owned = False
        yield
        if owned:
            state["predictor"].close()

    app = FastAPI(title="Chess human-move and result predictor", version="0.1", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok", "models_loaded": state["predictor"] is not None}

    @app.post("/predict")
    def predict(req: PredictRequest):
        p = state["predictor"]
        if p is None:
            raise HTTPException(status_code=503, detail="Models are still loading.")
        try:
            board, total = board_from_text(req.fen if req.fen is not None else req.pgn, req.ply)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        with lock:
            for pe in req.precomputed_evals:
                try:
                    p.sf.add_precomputed(pe.fen, [line.model_dump() for line in pe.lines])
                except ValueError as e:
                    raise HTTPException(status_code=400, detail=f"Bad precomputed eval FEN: {e}")
            result = p.analyze(board, req.white_elo, req.black_elo, req.rating_aware)
        result["input"] = {"type": "pgn" if req.pgn is not None else "fen",
                           "total_plies": total, "ply_used": len(board.move_stack)}
        return result

    return app


app = create_app()
