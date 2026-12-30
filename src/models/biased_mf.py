"""Biased matrix factorization trained with hand-written SGD (notebook 02)."""
import numpy as np
import pandas as pd
from numba import njit

from ..evaluation.metrics import rmse_mae

@njit
def sgd_epoch(u, i, y, mu, bu, bi, P, Q, lr, reg, order):
    """One SGD pass over the observed ratings (visited in `order`). Updates bu, bi, P, Q IN PLACE.
    Implements exactly the course update rules; returns the training RMSE measured *before* each update."""
    k = P.shape[1]
    se = 0.0
    for idx in order:
        a, b = u[idx], i[idx]
        dot = 0.0
        for f in range(k):
            dot += P[a, f] * Q[b, f]
        e = y[idx] - (mu + bu[a] + bi[b] + dot)       # e_ui = r_ui - r_hat_ui
        se += e * e
        bu[a] += lr * (e - reg * bu[a])
        bi[b] += lr * (e - reg * bi[b])
        for f in range(k):                             # simultaneous update of p_u and q_i
            p, q = P[a, f], Q[b, f]
            P[a, f] += lr * (e * q - reg * p)
            Q[b, f] += lr * (e * p - reg * q)
    return np.sqrt(se / len(order))


@njit
def predict_pairs(u, i, mu, bu, bi, P, Q):
    """r_hat_ui = mu + b_u + b_i + p_u . q_i for arrays of (u, i) pairs (not clipped)."""
    out = np.empty(len(u))
    for n in range(len(u)):
        d = 0.0
        for f in range(P.shape[1]):
            d += P[u[n], f] * Q[i[n], f]
        out[n] = mu + bu[u[n]] + bi[i[n]] + d
    return out


def arrays(df):
    """(u, i, r) as the dtypes numba expects."""
    return df.u.values.astype(np.int64), df.i.values.astype(np.int64), df.r.values.astype(np.float64)


def fit_mf(train_df, n_users, n_items, k, reg, lr=0.01, decay=1.0, epochs=40, patience=None, val_df=None, seed=42, init_std=0.1):
    """Train biased MF by SGD.

    lr_t = lr * decay**t   (decay=1 -> constant learning rate, decay<1 -> exponential schedule)
    If val_df is given the validation RMSE is tracked every epoch, the parameters of the BEST epoch are
    returned and, when `patience` is set, training stops after `patience` epochs without improvement.
    Returns (model_dict, history_dataframe, best_epoch).
    """
    rng = np.random.default_rng(seed)
    u, i, y = arrays(train_df)
    mu = float(y.mean())
    bu, bi = np.zeros(n_users), np.zeros(n_items)
    P, Q = rng.normal(0, init_std, (n_users, k)), rng.normal(0, init_std, (n_items, k))
    if val_df is not None:
        vu, vi, vy = arrays(val_df)
    hist, best, best_ep, snap = [], np.inf, epochs, None
    for ep in range(1, epochs + 1):
        trm = sgd_epoch(u, i, y, mu, bu, bi, P, Q, lr * decay ** (ep - 1), reg, rng.permutation(len(y)))
        row = {"epoch": ep, "train_rmse": trm}
        if val_df is not None:
            row["val_rmse"] = rmse_mae(predict_pairs(vu, vi, mu, bu, bi, P, Q), vy)[0]
            if row["val_rmse"] < best:
                best, best_ep, snap = row["val_rmse"], ep, (bu.copy(), bi.copy(), P.copy(), Q.copy())
        hist.append(row)
        if val_df is not None and patience is not None and ep - best_ep >= patience:
            break
    if snap is not None:
        bu, bi, P, Q = snap
    return {"mu": mu, "bu": bu, "bi": bi, "P": P, "Q": Q}, pd.DataFrame(hist), best_ep


def predict_df(m, df):
    """Predicted ratings (unclipped) for a dataframe of (u, i) pairs."""
    u, i, _ = arrays(df)
    return predict_pairs(u, i, m["mu"], m["bu"], m["bi"], m["P"], m["Q"])


def mf_scores(m, users, use_item_bias=True):
    """Ranking scores for `users` over all items. b_u is constant per user so it cannot change the ranking."""
    s = m["P"][users] @ m["Q"].T
    return s + m["bi"][None, :] if use_item_bias else s
