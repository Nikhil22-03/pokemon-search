"""The searchable index.

For every image: its CLIP vector and the Pokemon it most likely shows (the
top few guesses, best first). For every Pokemon name: a CLIP text vector.
All vectors have length 1, so a dot product between any two of them is their
cosine similarity.
"""
import json

import numpy as np


class ImageIndex:
    def __init__(self, files, vectors, names, name_vectors, guesses, confidence):
        self.files = files  # image file names, row i of `vectors` is files[i]
        self.vectors = vectors  # (n_images, dim)
        self.names = names  # Pokemon names, row j of `name_vectors` is names[j]
        self.name_vectors = name_vectors  # (n_names, dim)
        self.guesses = np.asarray(guesses)  # (n_images, top): indices into names, best first
        self.confidence = np.asarray(confidence)  # (n_images, top): probability of each guess

    def top(self, scores, k):
        """The k images with the highest scores, best first."""
        best = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in best]

    def similar(self, image_id, k=24):
        """Images that look like image_id (the image itself is left out)."""
        hits = self.top(self.vectors @ self.vectors[image_id], k + 1)
        return [(i, s) for i, s in hits if i != image_id][:k]

    def guess(self, image_id):
        """The most likely name for an image and its probability."""
        return self.names[self.guesses[image_id][0]], float(self.confidence[image_id][0])

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        # float16 halves the file size; the lost precision doesn't change rankings
        np.save(folder / "vectors.npy", self.vectors.astype(np.float16))
        np.save(folder / "name_vectors.npy", self.name_vectors.astype(np.float16))
        meta = {
            "files": self.files,
            "names": self.names,
            "guesses": self.guesses.tolist(),
            # float64 first, or the rounded float32 values print as 0.9366999864578247
            "confidence": np.round(self.confidence.astype(np.float64), 4).tolist(),
        }
        (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, folder):
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        return cls(
            meta["files"],
            np.load(folder / "vectors.npy").astype(np.float32),
            meta["names"],
            np.load(folder / "name_vectors.npy").astype(np.float32),
            meta["guesses"],
            meta["confidence"],
        )
