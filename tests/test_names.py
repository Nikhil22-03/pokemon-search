import numpy as np

from conftest import unit
from search.names import guess_names, load_names


def test_each_image_gets_its_closest_names_best_first():
    images = np.stack([unit(1, 0.1), unit(0.1, 1)])
    text = np.stack([unit(1, 0), unit(0, 1)])
    best, confidence = guess_names(images, text, top=2)
    assert best.tolist() == [[0, 1], [1, 0]]
    assert all(0.5 < c <= 1 for c in confidence[:, 0])
    assert np.allclose(confidence.sum(axis=1), 1)


def test_load_names_makes_them_readable(tmp_path):
    f = tmp_path / "names.txt"
    f.write_text("pikachu\ntapu-koko\n\n", encoding="utf-8")
    assert load_names(f) == ["Pikachu", "Tapu Koko"]
