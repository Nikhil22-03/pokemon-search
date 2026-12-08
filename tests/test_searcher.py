from conftest import unit
from search.searcher import Searcher


class FakeClip:
    def __init__(self, vector):
        self.vector = vector

    def encode_texts(self, texts):
        return [self.vector]


def test_knowledge_can_beat_looks(index):
    # image b looks a bit closer to the query, but the query is a much better
    # description of Pikachu, the guess for image a
    query = unit(0.9, 1, 0)
    assert (index.vectors @ query).argmax() == 1
    results = Searcher(index, FakeClip(query)).by_text("whatever", k=3)
    assert [r["guess"] for r in results][0] == "Pikachu"


def test_result_fields(index):
    first = Searcher(index, FakeClip(unit(0, 0, 1))).by_text("ghost", k=1)[0]
    assert first == {"id": 2, "image": "/images/c.jpg", "score": first["score"],
                     "guess": "Gastly", "guess_confidence": 0.8}
