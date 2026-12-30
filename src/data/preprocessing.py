"""Index mapping, per-user chronological split (notebook 01) and sparse matrices."""
import numpy as np
import scipy.sparse as sp

def to_csr(df, n_users, n_items, values=None):
    """Build a sparse user x item matrix from a (u, i) dataframe. Binary if values is None."""
    v = np.ones(len(df), np.float32) if values is None else np.asarray(values, np.float32)
    return sp.csr_matrix((v, (df.u.values, df.i.values)), shape=(n_users, n_items))


def temporal_split(ratings):
    """Map ids to 0..n-1 and split each user's history 80/10/10 by time.

    Returns (train, val, test, n_users, n_items) with columns u, i, r, t.
    """
    df = ratings.copy()
    df["u"] = df.userId.astype("category").cat.codes
    df["i"] = df.movieId.astype("category").cat.codes
    df = df.rename(columns={"rating": "r", "timestamp": "t"})
    df = df.sort_values(["u", "t", "i"], kind="stable").reset_index(drop=True)
    frac = (df.groupby("u").cumcount() + 1) / df.groupby("u").u.transform("size")
    df["split"] = np.select([frac <= .8, frac <= .9], ["train", "val"], default="test")
    parts = [df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")]
    return (*parts, int(df.u.max()) + 1, int(df.i.max()) + 1)
