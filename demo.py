"""Preliminary functional demo: baselines vs. the advanced model (biased MF trained with SGD).

It does NOT retrain anything. It reads the results saved by the notebooks (folder `results/`) and the
MovieLens 1M files (folder `data/ml-1m/`), then for one user it shows:
  * the movies the user liked (train + validation period),
  * the Top-5 recommended by each model (two baselines, the advanced model, PureSVD extension),
  * which of the Top-10 movies the user really liked later (test period).

Usage (from the project root, after running notebooks 01-04):
    python demo.py                 # a default user
    python demo.py --user-id 42    # a MovieLens user id (1 to 6040)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
EXPECTED_SPLIT = (797758, 99692, 102759)   # train / val / test sizes produced by notebook 01

MODELS = [
    ("Most-Popular        (baseline)", "popular"),
    ("Item-kNN            (baseline)", "itemknn"),
    ("Biased MF with SGD  (advanced)", "mf_rank_opt"),
    ("PureSVD             (extension)", "puresvd"),
]


def load_data(data_dir):
    """Rebuild the same item indices and per-user chronological split as notebook 01."""
    ratings = pd.read_csv(data_dir / "ratings.dat", sep="::", engine="python", encoding="latin-1",
                          names=["userId", "movieId", "rating", "timestamp"])
    movies = pd.read_csv(data_dir / "movies.dat", sep="::", engine="python", encoding="latin-1",
                         names=["movieId", "title", "genres"])
    ratings["u"] = ratings.userId.astype("category").cat.codes
    item_cat = ratings.movieId.astype("category")
    ratings["i"] = item_cat.cat.codes
    ratings = ratings.rename(columns={"rating": "r", "timestamp": "t"})
    ratings = ratings.sort_values(["u", "t", "i"], kind="stable").reset_index(drop=True)
    pos = ratings.groupby("u").cumcount() + 1
    frac = pos / ratings.groupby("u").u.transform("size")
    ratings["split"] = np.select([frac <= .8, frac <= .9], ["train", "val"], default="test")
    sizes = ratings.split.value_counts()
    got = (int(sizes["train"]), int(sizes["val"]), int(sizes["test"]))
    if EXPECTED_SPLIT is not None and got != EXPECTED_SPLIT:
        sys.exit(f"The split {got} differs from the notebooks {EXPECTED_SPLIT}: check data/ml-1m/ (original MovieLens 1M files).")
    items = pd.DataFrame({"i": np.arange(len(item_cat.cat.categories)),
                          "movieId": item_cat.cat.categories.values}).merge(movies, on="movieId", how="left")
    return ratings, items


def show_tables(res_dir):
    """Print the final result tables saved by the notebooks."""
    rating = pd.read_csv(res_dir / "final_table_rating.csv", index_col=0)
    ranking = pd.read_csv(res_dir / "final_table_ranking.csv", index_col=0)
    print("=" * 78)
    print("RATING PREDICTION on the test set (RMSE, MAE: lower is better)")
    print(rating.round(4).to_string())
    print("\nTOP-10 RANKING on the test set (Recall@10, nDCG@10: higher is better)")
    print(ranking[["Recall@10", "nDCG@10", "Coverage"]].round(4).to_string())
    print("=" * 78)


def show_user(user_id, ratings, items, res_dir):
    """Show a user's tastes and the recommendations of every model."""
    z0 = np.load(res_dir / "top10_popular.npz")
    users = z0["users"]
    u = int(user_id) - 1                       # MovieLens ids 1..6040 map to codes 0..6039
    if u not in users:
        u = int(users[np.searchsorted(users, u) % len(users)])
        print(f"(User {user_id} has no test movies to evaluate; showing user {u + 1} instead.)")
    seen = ratings[(ratings.u == u) & (ratings.split != "test")]
    liked = seen.sort_values(["r", "t"], ascending=[False, False]).head(6)
    held = ratings[(ratings.u == u) & (ratings.split == "test") & (ratings.r >= 4)]
    held_items = set(held.i.tolist())
    title = items.title

    print(f"\nUSER {u + 1}  ({len(seen)} ratings before the test period)")
    print("Liked so far     :", " | ".join(title[liked.i].values))
    print("Liked later (test):", " | ".join(title[held.i].values[:6]) or "-")
    for name, f in MODELS:
        z = np.load(res_dir / f"top10_{f}.npz")
        top = z["top"][np.searchsorted(z["users"], u)]
        hits = [t for t in top if t in held_items]
        print(f"\n{name}")
        print("   Top-5 :", " | ".join(title[top[:5]].values))
        print(f"   Hits in its Top-10: {len(hits)} of {len(held_items)} liked later"
              + (" -> " + " | ".join(title[hits].values) if hits else ""))


def main():
    """Command-line entry point."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user-id", type=int, default=100, help="MovieLens user id (1 to 6040), default 100")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "ml-1m")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    a = ap.parse_args()
    show_tables(a.results)
    print("Loading MovieLens 1M (about 20 seconds)...")
    ratings, items = load_data(a.data)
    show_user(a.user_id, ratings, items, a.results)


if __name__ == "__main__":
    main()