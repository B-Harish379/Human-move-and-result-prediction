import os

import pytest

from src.models.model_a.model import CHECKPOINTS as MOVE_DIR
from src.models.model_b.model import CHECKPOINTS as RESULT_DIR


@pytest.fixture(scope="session")
def predictor():
    have = (os.path.exists(os.path.join(MOVE_DIR, "move_aware.txt"))
            and os.path.exists(os.path.join(RESULT_DIR, "result_meta.json")))
    if not have:
        pytest.skip("trained checkpoints not found (run the two train scripts first)")
    from src.serving.predictor import Predictor
    from tests.fakes import FakeMaia, FakeStockfish
    return Predictor(maia=FakeMaia(), sf=FakeStockfish())
