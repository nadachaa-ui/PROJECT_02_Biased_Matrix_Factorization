"""RMSE, MAE, Recall@K, nDCG@K, coverage (notebook 02)."""
import numpy as np
from scipy.stats import rankdata

from ..data.preprocessing import to_csr

def rmse_mae(pred, y):
    """RMSE and MAE of predictions clipped to the valid rating range [1, 5]."""
    err = np.clip(pred, 1.0, 5.0) - y
    return float(np.sqrt(np.mean(err ** 2))), float(np.mean(np.abs(err)))


def rank_eval(score_fn, seen_df, target_df, n_users, n_items, K=10, thr=4, chunk=1000, pop=None):
    """Full-ranking Top-K evaluation (every unseen item is a candidate - no sampled negatives).

    score_fn(users) -> (len(users), n_items) score matrix.
    seen_df   : interactions the model may use / that must NOT be recommended again.
    target_df : held-out interactions; an item is *relevant* if its rating >= thr.
    Returns Recall@K, nDCG@K (binary gain, IDCG over min(|rel|, K)), catalogue coverage,
    mean popularity percentile of recommended items, and the raw Top-K matrix.
    """
    seen = to_csr(seen_df, n_users, n_items).astype(bool).tocsr()
    rel_df = target_df[target_df.r >= thr]
    rel = to_csr(rel_df, n_users, n_items).astype(bool).tocsr()
    users = np.unique(rel_df.u.values)
    disc = 1.0 / np.log2(np.arange(2, K + 2))
    cum_disc = np.cumsum(disc)
    rec, ndc, tops = [], [], []
    for s in range(0, len(users), chunk):
        us = users[s:s + chunk]
        S = np.array(score_fn(us), dtype=np.float32)          # private copy
        S[seen[us].toarray()] = -np.inf                       # never re-recommend seen items
        top = np.argpartition(-S, K, axis=1)[:, :K]
        order = np.argsort(-np.take_along_axis(S, top, 1), axis=1)
        top = np.take_along_axis(top, order, 1)
        relm = rel[us].toarray()
        hit = np.take_along_axis(relm, top, 1).astype(np.float32)
        nrel = relm.sum(1)
        rec.append(hit.sum(1) / nrel)
        ndc.append((hit * disc).sum(1) / cum_disc[np.minimum(nrel, K).astype(int) - 1])
        tops.append(top)
    top = np.vstack(tops)
    out = {"recall": float(np.concatenate(rec).mean()), "ndcg": float(np.concatenate(ndc).mean()),
           "coverage": float(len(np.unique(top)) / n_items), "n_users": int(len(users))}
    if pop is not None:
        from scipy.stats import rankdata
        pct = rankdata(pop) / len(pop)                          # 1.0 = most popular item
        out["avg_pop_pct"] = float(pct[top].mean())
    out["users"], out["top"] = users, top
    return out


def brief(d):
    """Metrics of a rank_eval result without the bulky arrays."""
    return {k: v for k, v in d.items() if k not in ("users", "top")}
