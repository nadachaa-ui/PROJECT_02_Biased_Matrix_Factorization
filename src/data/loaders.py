"""MovieLens 1M download and loading (extracted from notebook 01)."""
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data" / "ml-1m"

def ensure_movielens_1m(data_dir=DATA):
    """Download + unzip MovieLens 1M into data/ml-1m if it is not already there (no big files are shipped in the repo)."""
    if (data_dir / "ratings.dat").exists():
        return
    url = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
    zpath = data_dir.parent / "ml-1m.zip"
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    print("downloading", url)
    urllib.request.urlretrieve(url, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(data_dir.parent)
    zpath.unlink()


def load_movielens(data_dir=DATA):
    """Return the (ratings, movies) dataframes of MovieLens 1M."""
    read = lambda name, cols: pd.read_csv(data_dir / name, sep="::", engine="python",
                                          encoding="latin-1", names=cols)
    return (read("ratings.dat", ["userId", "movieId", "rating", "timestamp"]),
            read("movies.dat", ["movieId", "title", "genres"]))
