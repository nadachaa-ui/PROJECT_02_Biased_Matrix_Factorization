# Dataset links

| Dataset | Use | Official page | Direct download |
|---|---|---|---|
| **MovieLens 1M** (1,000,209 ratings, 6,040 users, 3,706 rated movies) | Project 3 (the only dataset used) | https://grouplens.org/datasets/movielens/1m/ | https://files.grouplens.org/datasets/movielens/ml-1m.zip |

Notebook `01_data_eda_split.ipynb` downloads and unzips the archive automatically into `data/ml-1m/`
(files `ratings.dat`, `movies.dat`, `users.dat`). If the machine has no internet access, download the zip manually,
unzip it so that the folder `data/ml-1m/ratings.dat` exists, and re-run the notebook.

Citation: F. M. Harper and J. A. Konstan. *The MovieLens Datasets: History and Context.* ACM TiiS 5(4), 2015.
