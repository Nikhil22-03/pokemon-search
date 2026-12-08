import numpy as np
import pytest

from search.index import ImageIndex


def unit(*values):
    v = np.array(values, dtype=np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def index():
    # three made-up images in a 3-d space, each with its two best name guesses
    vectors = np.stack([unit(1, 0, 0), unit(0, 1, 0), unit(0, 0, 1)])
    names = ["Pikachu", "Raichu", "Gastly"]
    name_vectors = np.stack([unit(1, 1, 0), unit(0, 0, 1), unit(0, 0, 1)])
    return ImageIndex(["a.jpg", "b.jpg", "c.jpg"], vectors, names, name_vectors,
                      guesses=[[0, 1], [1, 0], [2, 1]],
                      confidence=[[0.9, 0.1], [0.6, 0.3], [0.8, 0.1]])
