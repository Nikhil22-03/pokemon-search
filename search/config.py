from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "data" / "images"
NAMES_FILE = ROOT / "data" / "pokemon_names.txt"
INDEX_DIR = ROOT / "index"

# SigLIP 2 (Google, 2025) through open_clip. I compared it with CLIP ViT-B-32
# and ViT-L-14 on this dataset (see README); it was the best at visual details
# while still small enough to index everything on a laptop CPU (~25 min).
MODEL_NAME = "ViT-B-16-SigLIP2"
PRETRAINED = "webli"
