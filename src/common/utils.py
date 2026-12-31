"""Small shared helpers."""
import os
import random

import numpy as np


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
