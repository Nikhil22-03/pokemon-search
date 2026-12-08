import numpy as np

from search.index import ImageIndex


def test_top_returns_best_first(index):
    assert [i for i, _ in index.top(np.array([0.1, 0.7, 0.3]), k=2)] == [1, 2]


def test_similar_leaves_out_the_image_itself(index):
    assert 0 not in [i for i, _ in index.similar(0, k=5)]
    assert len(index.similar(0, k=5)) == 2


def test_save_and_load(index, tmp_path):
    index.save(tmp_path)
    loaded = ImageIndex.load(tmp_path)
    assert loaded.files == index.files
    assert loaded.guess(2) == ("Gastly", 0.8)
    assert np.allclose(loaded.vectors, index.vectors, atol=1e-3)
    assert np.allclose(loaded.name_vectors, index.name_vectors, atol=1e-3)
