"""Bias model, Item-kNN (Project 2) and PureSVD baselines (notebook 03)."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds

from ..data.preprocessing import to_csr

def fit_bias_model(df, n_users, n_items, lam_i=25.0, lam_u=10.0):
    """Regularised global + item + user bias (closed-form shrunk means). Returns (mu, bu, bi)."""
    mu = float(df.r.mean())
    g = df.groupby("i").r
    bi = np.zeros(n_items); s = (g.sum() - mu * g.count()) / (lam_i + g.count()); bi[s.index.values] = s.values
    res = df.r.values - mu - bi[df.i.values]
    gu = pd.Series(res).groupby(df.u.values)
    bu = np.zeros(n_users); s = gu.sum() / (lam_u + gu.count()); bu[s.index.values] = s.values
    return mu, bu, bi


class ItemSimilarity:
    """Adjusted-cosine item-item similarity + co-rating counts, computed once from a training dataframe."""
    def __init__(self, df, n_users, n_items):
        """Compute similarities and co-rating counts from the dataframe df."""
        self.n_items = n_items
        self.R = to_csr(df, n_users, n_items, df.r.values)
        self.B = to_csr(df, n_users, n_items)                                   # binary "has rated"
        cnt_u = np.maximum(np.diff(self.R.indptr), 1)
        u_mean = np.asarray(self.R.sum(1)).ravel() / cnt_u
        Rc = self.R.tocoo(); Rc = sp.csr_matrix((Rc.data - u_mean[Rc.row], (Rc.row, Rc.col)), shape=self.R.shape)
        nrm = np.sqrt(np.asarray(Rc.multiply(Rc).sum(0)).ravel()) + 1e-9
        S = (Rc.T @ Rc).toarray() / np.outer(nrm, nrm)
        np.fill_diagonal(S, 0)
        self.S = S.astype(np.float32)
        self.co = (self.B.T @ self.B).toarray().astype(np.float32)      # co-rating counts n_ij
        cnt_i = np.asarray(self.B.sum(0)).ravel()
        self.item_mean = np.where(cnt_i > 0, np.asarray(self.R.sum(0)).ravel() / np.maximum(cnt_i, 1), df.r.mean())

    def neighbours(self, k, shrink):
        """Sparse matrix Sk (items x items): row i keeps the k largest POSITIVE shrunk similarities of item i."""
        S = self.S * (self.co / (self.co + shrink)) if shrink > 0 else self.S
        idx = np.argpartition(-S, k, axis=1)[:, :k]
        rows = np.arange(self.n_items)[:, None]
        Sk = np.zeros_like(S); Sk[rows, idx] = np.maximum(S[rows, idx], 0)
        return sp.csr_matrix(Sk)

    def rating_matrices(self, Sk, centred):
        """Dense (num, den) matrices of the weighted-average formula for ALL (user, item) pairs."""
        if centred:
            Rc = self.R.tocoo()
            M = sp.csr_matrix((Rc.data - self.item_mean[Rc.col], (Rc.row, Rc.col)), shape=self.R.shape)
        else:
            M = self.R
        return (M @ Sk.T).toarray(), (self.B @ abs(Sk).T).toarray()

    def predict(self, Sk, df, centred):
        """Rating prediction for the (u, i) pairs of df."""
        num, den = self.rating_matrices(Sk, centred)
        u, i = df.u.values, df.i.values
        ok = den[u, i] > 1e-9
        avg = np.where(ok, num[u, i] / np.maximum(den[u, i], 1e-9), 0.0)
        return (self.item_mean[i] + avg) if centred else np.where(ok, avg, self.item_mean[i])

    def rank_scores(self, Sk):
        """Similarity-mass scores for ALL users: B @ Sk^T."""
        return (self.B @ Sk.T).toarray()


def puresvd(df, n_users, n_items, k, seed=42):
    """Truncated SVD of the raw rating matrix. Returns user factors (U*S) and item factors (V)."""
    U, s, Vt = svds(to_csr(df, n_users, n_items, df.r.values), k=k, random_state=seed)
    return (U * s).astype(np.float32), Vt.astype(np.float32)
