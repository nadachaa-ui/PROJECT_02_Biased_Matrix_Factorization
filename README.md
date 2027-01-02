  # Project 3 — Biased Matrix Factorization (SVD / FunkSVD) on MovieLens 1M

*Machine Learning — Recommendation Systems 2026–2027 · Prof. A. Moussaoui · 4th year AI Engineering · Univ. Ferhat Abbas Sétif 1*

| | |
|---|---|
| **Group number / leader** | 02 / Chaaraoui Nada |
| **Members** (first name, last name, student ID) | Chaaraoui Nada (leader, 232335476403), Mohammedi Zahra Malika Olaa (232335346409) |
| **Project** | P3 — Biased Matrix Factorization (SVD / FunkSVD) · FACILE · CLASSIQUE |
| **Dataset** | MovieLens 1M (see `data/dataset_links.md`) |

A biased matrix-factorization recommender (r̂ᵤᵢ = μ + bᵤ + bᵢ + pᵤᵀqᵢ) **trained with hand-written SGD**, evaluated with a
**time-aware split** on both **rating prediction** (RMSE/MAE) and **Top-10 ranking** (Recall@10, nDCG@10), and compared with
**Most-Popular**, **Item-kNN** (Project 2) and a ranking-oriented **PureSVD**.

## Results (test set, per-user chronological split)

| Rating prediction | RMSE | MAE |
|---|---:|---:|
| Global mean | 1.1609 | 0.9581 |
| Bias model (μ+bᵤ+bᵢ) | 0.9288 | 0.7326 |
| Item-kNN (mean-centred, k=200) | 0.8855 | 0.6897 |
| **Biased MF / SGD (k=10, λ=0.05)** | **0.8727** | **0.6835** |

| Top-10 ranking (5,821 test users) | Recall@10 | nDCG@10 | Catalogue coverage |
|---|---:|---:|---:|
| Most-Popular | 0.0479 | 0.0569 | 4.0 % |
| Item-kNN (k=50, shrink=100) | 0.0679 | 0.0723 | 17.3 % |
| Biased MF, RMSE-tuned (k=10, λ=0.05) | 0.0231 | 0.0246 | 21.7 % |
| Biased MF, nDCG-tuned (k=20, λ=0.01) | 0.0294 | 0.0363 | 20.7 % |
| PureSVD (k=20, extension) | **0.0887** | **0.0881** | 19.7 % |

**Main finding.** Biased MF is the best *rating predictor* but, tuned for RMSE, it is a poor *Top-N ranker* (below Most-Popular):
the explicit-feedback loss only sees the ratings users chose to give, so it over-trusts obscure films with a few enthusiastic ratings
(33 % of its Top-10 items have < 50 ratings). Two jobs → two models. All numbers are produced by the notebooks (fixed seed 42).

## Installation
Python 3.12 is required. Dependencies are pinned in `requirements.txt`.

## Source package and live demo
```bash
pip install -r requirements.txt
python -m src.run_pipeline          # final models and test tables, from the 03_CODE folder
python dashboard/tools/build_data.py   # rebuild dashboard data (after the notebooks)
```
Open `dashboard/index.html` in a browser for the demo (works offline, no server needed).

## How to run

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install notebook                                      # or use JupyterLab / VS Code
cd notebooks && jupyter notebook
```
Run the notebooks **in order** (≈ 4–5 min in total on a laptop CPU, no GPU needed):

| # | Notebook | Content | PDF requirement covered |
|---|---|---|---|
| 01 | `01_data_eda_split.ipynb` | download MovieLens 1M, EDA (sparsity, long tail, activity, genres), **time-aware per-user 80/10/10 split**, leakage check | data pipeline, no random split |
| 02 | `02_biased_mf_sgd.ipynb` | **SGD updates from scratch** (numba-compiled, verified against the formulas and a numerical gradient), learning-rate schedules, **grid k∈{10,20,50,100} × λ∈{0.01,0.02,0.05,0.1}**, final RMSE + Recall@10 + nDCG@10, sparsity study | MVP 1, 2, 3 + extensions |
| 03 | `03_baselines_popularity_itemknn.ipynb` | global mean, bias model, **Most-Popular**, **Item-kNN** (adjusted cosine + shrinkage), PureSVD | MVP 5, "strong baselines" |
| 04 | `04_comparison_visualisation_analysis.ipynb` | final tables, **t-SNE / PCA of item factors coloured by dominant genre**, popularity bias, cold-start & sparsity analysis, qualitative examples, limitations/ethics | MVP 4, cold-start/sparsity/bias discussion |

All notebooks are saved **with their outputs**; intermediate artefacts go to `data/processed/` and `results/`, figures to `figures/`
(ready for the report).

## Folder layout
```
03_CODE/
├── README.md · requirements.txt · LICENSE (MIT, original author)
├── src/          data/ (loaders, preprocessing) · models/ · evaluation/ · run_pipeline.py
├── notebooks/    01…04 *.ipynb
├── dashboard/    offline HTML demo
├── data/         dataset_links.md (ml-1m/ is downloaded, not versioned)
├── results/      metrics, learned factors, Top-10 lists
└── figures/      PNG figures
```

## What was changed compared with the original GitHub project
Original: *hashtro9-rgb/movie-recommender* (MIT, © 2026 Gabriel Alegre Caña) — one `analysis/recommender.py` script + HTML dashboard.

| Course requirement (Project 3 / common rules) | Original project | This version |
|---|---|---|
| SGD updates implemented from scratch | ✗ used `scipy.sparse.linalg.svds` | ✓ FunkSVD SGD, verified by unit/gradient check |
| Grid search k ∈ {10,20,50,100} and several λ | ✗ k∈{10..50} only, no λ | ✓ 4 × 4 grid with early stopping |
| RMSE **and** Recall@10 **and** nDCG@10 for the model | ✗ ranking done with a different model | ✓ same MF evaluated on both tasks |
| Time-aware / leave-one-out evaluation, no random split | ✗ random 90/10 | ✓ per-user chronological 80/10/10 + leakage assertion |
| t-SNE/PCA of item factors coloured by genre | ✓ (PureSVD factors) | ✓ on the biased-MF factors + quantitative purity check |
| Compare with popularity **and** Item-kNN | ✗ item-CF for RMSE only | ✓ both, ranking and rating, tuned on validation |
| Hyper-parameters chosen without touching test | ✗ | ✓ train / validation / test, retrain on train+val |
| Cold-start, sparsity, popularity-bias discussion | partial | ✓ measured (buckets, data-size study, exposure/Gini) |
| Reproducibility (README, pinned requirements, seeds, download script) | partial | ✓ |
| Notebooks as `.ipynb`, docstrings | ✗ one `.py` | ✓ four notebooks, docstring on every function |

Reused from the original (credited in the notebooks): the EDA ideas, the dominant-genre priority list, the closed-form damped bias model
(λᵢ=25, λᵤ=10) and the PureSVD-for-ranking idea.
The original HTML dashboard was replaced by a new one in `dashboard/`, built from the notebook results.

## Extensions (course: solo = MVP + 1, pair = MVP + 2)
1. Learning-rate schedules (constant vs exponential decay) and their effect on convergence / over-fitting.
2. Data-sparsity study (RMSE vs fraction of the training history) **and** PureSVD as a ranking-oriented MF, plus popularity-bias metrics.

## Limitations (details in notebook 04, §5)
Single seed (no confidence intervals); per-user chronological split still uses other users' later data; MovieLens users are self-selected;
item cold-start is only 0.03 % of test ratings, so it is discussed rather than stressed; SGD is sequential (fine at this scale).

## References
* Koren, Bell, Volinsky, *Matrix Factorization Techniques for Recommender Systems*, IEEE Computer, 2009.
* Funk, *Netflix Update: Try This at Home*, 2006 (FunkSVD).
* Sarwar et al., *Item-based Collaborative Filtering Recommendation Algorithms*, WWW 2001.
* Cremonesi, Koren, Turrin, *Performance of Recommender Algorithms on Top-N Recommendation Tasks*, RecSys 2010.
* Harper & Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS 2015.
* Resnick et al., *GroupLens*, CSCW 1994 · Herlocker et al., SIGIR 1999 · Ricci, Rokach, Shapira (eds.), *Recommender Systems Handbook*.

## Tools used (declaration required by the course rules)
This code adaptation was produced with the help of an LLM assistant (Claude, Anthropic). The group must review it, understand every
cell, and declare the tool in the "Tools Used" section of the report.
## Contributors

We welcome contributions to this project.

### Contributors

- **nadacha-ui** — Project documentation and improvements.
