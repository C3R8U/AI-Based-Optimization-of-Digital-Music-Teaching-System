import os
import random
import numpy as np
import tensorflow as tf

def set_seed(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)
