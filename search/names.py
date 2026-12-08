"""Zero-shot labelling: guess which Pokemon is in each image.

The dataset has no labels, but CLIP can compare an image with the sentence
"a picture of Pikachu, a pokemon" just as well as with a search query. So we
write sentences for every Pokemon (all 1025 of them), encode them once, and
for every image pick the name whose sentences it is closest to.
"""
import numpy as np

# The dataset mixes official artwork and small game sprites, so each name gets
# a few phrasings and we average them ("prompt ensembling" from the CLIP paper).
TEMPLATES = [
    "a picture of {}, a pokemon",
    "official artwork of {}, the pokemon",
    "a pixel art sprite of {}, the pokemon",
]


def load_names(path):
    """Names from the file, made readable: pokeapi ids look like "mr-mime"."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip().replace("-", " ").title() for line in lines if line.strip()]


def name_vectors(clip, names):
    per_template = [clip.encode_texts([t.format(n) for n in names]) for t in TEMPLATES]
    vectors = np.mean(per_template, axis=0)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def guess_names(image_vectors, text_vectors, logit_scale=100.0, top=5):
    """For every image: the `top` best matching names (as indices into the
    name list) and their probabilities, best first.

    logit_scale is the model's learned temperature; it turns cosine
    similarities (all fairly close together) into a usefully peaked softmax.
    """
    logits = logit_scale * image_vectors @ text_vectors.T
    logits -= logits.max(axis=1, keepdims=True)  # avoids overflow in exp
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    best = np.argsort(-probs, axis=1)[:, :top]
    return best, np.take_along_axis(probs, best, axis=1)
