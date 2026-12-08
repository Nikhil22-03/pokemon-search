"""Sanity check: do plain-English descriptions find the right Pokemon?

    python evaluate.py

For each description we know which Pokemon it should find. A query counts as
a hit if that Pokemon's name is among the guessed names of the top 5 results.
The guesses come from the same CLIP model, so this is a sanity check, not a
proper benchmark with human labels.
"""
from search.clip_model import Clip
from search.config import INDEX_DIR
from search.index import ImageIndex
from search.searcher import Searcher

CASES = [
    ("a round yellow pokemon", "Pikachu"),
    ("an electric mouse with red cheeks", "Pikachu"),
    ("a blue turtle with cannons on its shell", "Blastoise"),
    ("an orange dragon with a flame on its tail", "Charizard"),
    ("a pink balloon that sings", "Jigglypuff"),
    ("a purple ghost with a big grin", "Gengar"),
    ("a green dinosaur with a plant bulb on its back", "Bulbasaur"),
    ("a yellow duck holding its head", "Psyduck"),
    ("a huge sleeping bear, blue and cream", "Snorlax"),
    ("a giant snake made of rocks", "Onix"),
    ("a fierce blue sea serpent", "Gyarados"),
    ("a small brown fox with a fluffy collar", "Eevee"),
    ("a magnet with eyes", "Magnemite"),
    ("a pink egg nurse", "Chansey"),
    ("a white and green psychic ballerina", "Gardevoir"),
]


def evaluate(searcher, verbose=True):
    hits = 0
    for query, expected in CASES:
        top = [r["guess"] for r in searcher.by_text(query, k=5)]
        hits += expected in top
        if verbose:
            print(f"{'ok  ' if expected in top else 'MISS'} {query:<50} -> {', '.join(top)}")
    return hits


def main():
    searcher = Searcher(ImageIndex.load(INDEX_DIR), Clip())
    hits = evaluate(searcher)
    print(f"\n{hits}/{len(CASES)} descriptions found the expected Pokemon in the top 5")


if __name__ == "__main__":
    main()
