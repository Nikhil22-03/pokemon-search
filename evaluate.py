"""Sanity check: do plain-English descriptions find the right Pokemon?

    python evaluate.py

For each description we know which Pokemon it should find. A query counts as
a hit if that Pokemon's name is among the guessed names of the top 5 results.
MRR (mean reciprocal rank) also rewards putting it higher: 1 if it is always
first, 0.5 if always second, and so on.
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


def evaluate(searcher):
    hits, reciprocal_ranks = 0, 0.0
    for query, expected in CASES:
        names = [r["guess"] for r in searcher.by_text(query, k=24)]
        # rank of the first result guessed as the expected Pokemon, 0 if none in the top 24
        rank = names.index(expected) + 1 if expected in names else 0
        found = 0 < rank <= 5
        hits += found
        reciprocal_ranks += 1 / rank if rank else 0
        print(f"{'ok  ' if found else 'MISS'} #{rank or '-':<3} {query:<50} -> {', '.join(names[:5])}")
    return hits, reciprocal_ranks / len(CASES)


def main():
    searcher = Searcher(ImageIndex.load(INDEX_DIR), Clip())
    hits, mrr = evaluate(searcher)
    print(f"\n{hits}/{len(CASES)} found in the top 5, MRR {mrr:.2f}")


if __name__ == "__main__":
    main()
