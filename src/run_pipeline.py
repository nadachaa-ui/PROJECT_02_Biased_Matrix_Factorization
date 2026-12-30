"""Train the selected configurations on train+validation and evaluate once on test.

Usage (from 03_CODE/):  python -m src.run_pipeline
The hyper-parameters are those selected on validation by notebooks 02 and 03.
"""
import numpy as np
import pandas as pd

from .data.loaders import ensure_movielens_1m, load_movielens
from .data.preprocessing import temporal_split
from .evaluation.metrics import rank_eval, rmse_mae
from .models.baselines import ItemSimilarity, fit_bias_model, puresvd
from .models.biased_mf import fit_mf, mf_scores, predict_df


def main():
    """Run the whole comparison and print the two result tables."""
    ensure_movielens_1m()
    ratings, _ = load_movielens()
    train, val, test, nu, ni = temporal_split(ratings)
    tv = pd.concat([train, val], ignore_index=True)
    y, u, i = test.r.values, test.u.values, test.i.values
    pop = np.bincount(tv.i.values, minlength=ni).astype(float)

    mu, bu, bi = fit_bias_model(tv, nu, ni)
    sim = ItemSimilarity(tv, nu, ni)
    mf_rmse = fit_mf(tv, nu, ni, k=10, reg=0.05, epochs=40)[0]
    mf_rank = fit_mf(tv, nu, ni, k=20, reg=0.01, epochs=12)[0]

    rating = {"Global mean": np.full(len(test), tv.r.mean()),
              "Bias model": mu + bu[u] + bi[i],
              "Item-kNN": sim.predict(sim.neighbours(min(200, ni - 1), 100), test, centred=True),
              "Biased MF": predict_df(mf_rmse, test)}
    print(f"{'Rating prediction':<28}{'RMSE':>8}{'MAE':>8}")
    for name, pred in rating.items():
        print(f"{name:<28}{rmse_mae(pred, y)[0]:8.4f}{rmse_mae(pred, y)[1]:8.4f}")

    knn = sim.rank_scores(sim.neighbours(min(50, ni - 1), 100))
    us_, vt = puresvd(tv, nu, ni, min(20, min(nu, ni) - 1))
    ranking = {"Most-Popular": lambda us: np.tile(pop, (len(us), 1)),
               "Item-kNN": lambda us: knn[us],
               "Biased MF (RMSE-tuned)": lambda us: mf_scores(mf_rmse, us),
               "Biased MF (nDCG-tuned)": lambda us: mf_scores(mf_rank, us),
               "PureSVD": lambda us: us_[us] @ vt}
    print(f"\n{'Top-10 ranking':<28}{'Recall':>8}{'nDCG':>8}")
    for name, score in ranking.items():
        r = rank_eval(score, tv, test, nu, ni)
        print(f"{name:<28}{r['recall']:8.4f}{r['ndcg']:8.4f}")


if __name__ == "__main__":
    main()
