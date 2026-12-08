"""Embed every image in data/images and save the index to index/.

    python build_index.py
"""
import time

import numpy as np

from search.clip_model import Clip
from search.config import IMAGE_DIR, INDEX_DIR, NAMES_FILE
from search.index import ImageIndex
from search.names import guess_names, load_names, name_vectors

BATCH_SIZE = 64
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}


def main():
    files = sorted(p.name for p in IMAGE_DIR.iterdir() if p.suffix.lower() in IMAGE_TYPES)
    if not files:
        raise SystemExit(f"no images in {IMAGE_DIR}, run download_data.py first")

    clip = Clip()
    print(f"embedding {len(files)} images on {clip.device}")

    start = time.time()
    chunks = []
    for i in range(0, len(files), BATCH_SIZE):
        batch = [IMAGE_DIR / f for f in files[i:i + BATCH_SIZE]]
        chunks.append(clip.encode_images(batch))
        done = min(i + BATCH_SIZE, len(files))
        print(f"\r  {done}/{len(files)}  ({time.time() - start:.0f}s)", end="", flush=True)
    print()
    vectors = np.concatenate(chunks)

    names = load_names(NAMES_FILE)
    names_encoded = name_vectors(clip, names)
    guesses, confidence = guess_names(vectors, names_encoded, clip.logit_scale)

    ImageIndex(files, vectors, names, names_encoded, guesses, confidence).save(INDEX_DIR)
    print(f"saved index to {INDEX_DIR}")


if __name__ == "__main__":
    main()
