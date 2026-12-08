from fastapi.testclient import TestClient

from app import create_app
from conftest import unit
from search.searcher import Searcher


class FakeClip:
    """Stands in for CLIP: 'yellow' points at image a, anything else at image c."""

    def encode_texts(self, texts):
        return [unit(1, 0, 0) if "yellow" in texts[0] else unit(0, 0, 1)]


def client(index):
    return TestClient(create_app(Searcher(index, FakeClip())))


def test_text_search(index):
    body = client(index).get("/api/search", params={"q": "round yellow", "k": 2}).json()
    assert body["results"][0]["image"] == "/images/a.jpg"
    assert body["results"][0]["guess"] == "Pikachu"
    assert len(body["results"]) == 2


def test_similar_images(index):
    body = client(index).get("/api/similar/0").json()
    assert sorted(r["id"] for r in body["results"]) == [1, 2]


def test_bad_requests(index):
    c = client(index)
    assert c.get("/api/search", params={"q": ""}).status_code == 422
    assert c.get("/api/similar/99").status_code == 404
