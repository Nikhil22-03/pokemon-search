"""Web app: a search box over the Pokemon images.

    python app.py   ->  http://127.0.0.1:8000
"""
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from search.config import IMAGE_DIR, INDEX_DIR, ROOT
from search.searcher import Searcher

STATIC_DIR = ROOT / "static"


def create_app(searcher):
    app = FastAPI(title="Pokemon image search")

    @app.get("/api/search")
    def search(q: str = Query(min_length=1, max_length=200), k: int = Query(24, ge=1, le=100)):
        return {"query": q, "results": searcher.by_text(q, k)}

    @app.get("/api/similar/{image_id}")
    def similar(image_id: int, k: int = Query(24, ge=1, le=100)):
        try:
            return {"results": searcher.by_image(image_id, k)}
        except KeyError:
            raise HTTPException(404, "no such image")

    @app.get("/")
    def home():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.mount("/images", StaticFiles(directory=IMAGE_DIR, check_dir=False), name="images")
    return app


if __name__ == "__main__":
    import uvicorn

    from search.clip_model import Clip
    from search.index import ImageIndex

    if not (INDEX_DIR / "vectors.npy").exists():
        raise SystemExit("no index yet, run build_index.py first")
    searcher = Searcher(ImageIndex.load(INDEX_DIR), Clip())
    uvicorn.run(create_app(searcher), host="127.0.0.1", port=8000)
