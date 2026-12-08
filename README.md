# Pokemon image search

Type something like "a round yellow pokemon" and get Pikachu back, searching
over a dataset of 7,357 Pokemon images that has no labels at all.

I built this for the Akto internship take-home (option 2).

![search](screenshots/search.png)

## How it works

The images have no tags, so the search has to work on what the pictures
show. I used SigLIP 2, a CLIP-style vision-language model (Google, open
weights, loaded through [open_clip](https://github.com/mlfoundations/open_clip)).
It has an image encoder and a text encoder trained so that a picture and a
sentence describing it end up close together in the same 768-dimensional space.

1. **Index once** (`build_index.py`): every image goes through the image
   encoder, giving 7,357 vectors, saved to `index/`.
2. **Name guesses** (`search/names.py`): I wrote a few sentences for each of
   the 1025 Pokemon ("official artwork of Pikachu, the pokemon", "a pixel art
   sprite of Pikachu, the pokemon", ...), encoded them, and labelled every
   image with its five closest names and how likely each one is. This is
   zero-shot classification. The best guess and its confidence show under
   each result.
3. **Search** (`search/searcher.py`): the query becomes `"a picture of <query>"`
   and goes through the text encoder. Every image then gets two scores:
   - **looks**: how close the image is to the query
   - **knowledge**: how well the query describes the Pokemon the image was
     labelled as, averaged over its five guesses and weighted by how likely
     each one is, so one wrong guess doesn't decide it

   Both are turned into z-scores (how far above average each image is) and
   added with equal weight.
4. **More like this**: clicking a result searches with that image's vector,
   which finds the same Pokemon in other art styles.

Why two scores? With looks alone, "a round yellow pokemon" returns things
that are literally round and yellow (Drowzee, Hypno, Kakuna), and Pikachu ranks
low. The text encoder, though, has read enough about Pokemon to link that
description to Pikachu, and the knowledge score brings that in. Looks still
matter for visual descriptions like "a magnet with eyes" (Magnemite).

All vectors are normalised, so similarity is a dot product. Brute force over
7k vectors takes about a millisecond, so no vector database is needed. A
query takes about 100 ms in total on a laptop CPU, almost all of it encoding
the text.

```
search/config.py       paths and model name
search/clip_model.py   loads the model, turns images / text into unit vectors
search/index.py        vectors, names, guesses; top-k; save/load
search/names.py        zero-shot name guess for every image
search/searcher.py     query -> ranked results (looks + knowledge)
build_index.py         embeds the dataset and writes index/
app.py                 FastAPI: /api/search, /api/similar/{id}, serves the page
static/                plain HTML/CSS/JS front end
evaluate.py            runs 15 descriptions, checks the top 5 and the rank
```

## Running it

Tested with Python 3.11 on Windows; nothing in it is Windows-specific.

```
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Linux / macOS
pip install -r requirements.txt

python download_data.py           # Kaggle dataset -> data/images (~130 MB, no login needed)
python app.py                     # http://127.0.0.1:8000
```

The first start downloads the model weights (about 1.5 GB) from Hugging Face. The
index for this dataset is already in `index/`. To rebuild it, run
`python build_index.py`: about 25 minutes on a laptop CPU, or a few minutes
if torch can see a GPU.

Tests use a fake encoder, so they don't need the model:

```
python -m pytest
```

## Choosing the model

I tried three models and checked the results by eye on queries where it's
obvious what should come back. `evaluate.py` turns that into a number: 15
descriptions, and a hit when the expected Pokemon is among the guessed names
of the top 5 results.

| Setup | Hits | Index time (CPU) | Notes |
|---|---|---|---|
| CLIP ViT-B-32 (LAION-2B), looks only | 9/15 | 8 min | Pikachu only #7 for "round yellow", "magnet with eyes" gives Unown |
| CLIP ViT-B-32 + knowledge | 10/15 | 8 min | Pikachu fixed, still bad at details |
| CLIP ViT-L-14 (DFN-2B), looks only | not run in full | ~107 min | no clear win over SigLIP 2 on a 680-image sample |
| SigLIP 2 ViT-B-16, looks only | 9/15 | 25 min | great at details, but Pikachu drops out for "round yellow" |
| SigLIP 2 ViT-B-16 + knowledge (best guess only) | 13/15 | 25 min | Pikachu #2 for "round yellow" |
| **SigLIP 2 ViT-B-16 + knowledge (top 5 guesses)** | **13/15** | 25 min | what the app uses; every hit is at #1 |

The last two rows tie on hits, so `evaluate.py` also prints MRR (mean
reciprocal rank: 1 when the expected Pokemon is always first, 0.5 when always
second). Using only the best guess gave 0.76; averaging over the top 5 guesses
gave 0.87. With one guess, an image the model is unsure about gets judged on
a name that is often wrong. For "a round yellow pokemon", a round yellow
non-Pikachu came first that way.

Knowledge weight: with the top 5 guesses, 0.5 gave 14/15 but MRR 0.76
(Pikachu #2 again), 0.75 gave 13/15 and 0.84, and 1.0 gave 13/15 and 0.87.
I went with 1.0, so looks and knowledge count equally: for a search engine,
the right Pokemon coming first matters more than one extra query scraping
into the top 5.

The two misses: "a green dinosaur with a plant bulb on its back" returns
Meganium instead of Bulbasaur, and "a pink egg nurse" doesn't find Chansey.
The guessed names come from the same model, so this is a sanity check, not a
benchmark with human labels.

| a magnet with eyes | a purple ghost with a big grin |
|---|---|
| ![magnet](screenshots/magnet.png) | ![ghost](screenshots/ghost.png) |

## Assumptions

- I read the garbled line in the assignment ("system one model [e.g. jev,
  laya]") as a **vision model** like CLIP or LLaVA. If "system one" means a
  fast, intuitive model rather than a step-by-step reasoning one, this fits as
  well: each search is a single forward pass. I went with a CLIP-style model
  because it puts text and images in the same space, which is exactly what
  search needs. LLaVA would mean captioning every image first and then doing
  text search on the captions. That's slower, and whatever the caption leaves
  out can't be found.
- "Free" means open weights that run locally: no paid API and no key.
- Pokemon names come from [PokeAPI's data](https://github.com/PokeAPI/pokeapi)
  (`data/pokemon_names.txt`). They're only used for the guesses and the
  knowledge score.

## Limitations

- Name guesses are often wrong for lesser-known Pokemon and tiny sprites.
  Guesses under 30% confidence are shown greyed out with a "?". The knowledge
  score uses the top five guesses to soften this, but if the right name isn't
  among them the image only has its looks to go on.
- Evolutions that look alike get mixed up (Magnemite / Magnezone,
  Kirlia / Gardevoir).
- Brute-force search is fine up to a few hundred thousand images. Beyond that
  I'd use an ANN index (FAISS, or pgvector if the data lives in Postgres).
