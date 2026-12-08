"""Download the Kaggle dataset into data/images.

    python download_data.py

The dataset is public, so no Kaggle login is needed. If the download is
blocked, get the zip from the Kaggle page by hand and unzip it so the .JPG
files end up in data/images.
"""
import shutil
import tempfile
import urllib.request
import zipfile

from search.config import IMAGE_DIR

URL = "https://www.kaggle.com/api/v1/datasets/download/djilax/pkmn-image-dataset"


def main():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = f"{tmp}/pkmn.zip"
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, archive)
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                if member.is_dir():
                    continue
                # the zip keeps images under data_ready/, flatten that away
                name = member.filename.rsplit("/", 1)[-1]
                with z.open(member) as src, open(IMAGE_DIR / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    print(f"{sum(1 for _ in IMAGE_DIR.iterdir())} images in {IMAGE_DIR}")


if __name__ == "__main__":
    main()
