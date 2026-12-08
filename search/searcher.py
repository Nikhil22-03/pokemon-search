"""Turns a query into ranked results, using two signals.

1. Looks: how close each image is to the query (image vs text vector).
   Good at visual descriptions, e.g. "a magnet with eyes".
2. Knowledge: how well the query describes the Pokemon the image most likely
   shows (name vs text vector). CLIP's text side has read a lot about Pokemon,
   so it links "a round yellow pokemon" to Pikachu even when other yellow,
   rounder Pokemon look closer.

The two are on different scales, so each is turned into a z-score (how many
standard deviations above average an image is) before adding them up.
"""
KNOWLEDGE_WEIGHT = 0.5


class Searcher:
    def __init__(self, index, clip):
        self.index = index
        self.clip = clip

    def by_text(self, query, k=24):
        # CLIP was trained on captions, so a caption-like sentence works better
        # than bare keywords
        q = self.clip.encode_texts([f"a picture of {query}"])[0]
        looks = self.index.vectors @ q
        knowledge = (self.index.name_vectors @ q)[self.index.guesses]
        scores = zscore(looks) + KNOWLEDGE_WEIGHT * zscore(knowledge)
        return self._results(self.index.top(scores, k))

    def by_image(self, image_id, k=24):
        if not 0 <= image_id < len(self.index.files):
            raise KeyError(image_id)
        return self._results(self.index.similar(image_id, k))

    def _results(self, hits):
        results = []
        for i, score in hits:
            name, confidence = self.index.guess(i)
            results.append({
                "id": i,
                "image": f"/images/{self.index.files[i]}",
                "score": round(score, 3),
                "guess": name,
                "guess_confidence": round(confidence, 3),
            })
        return results


def zscore(x):
    return (x - x.mean()) / (x.std() + 1e-9)
