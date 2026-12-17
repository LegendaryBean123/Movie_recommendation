"""
One-time preprocessing step.

Reads the MovieLens ratings, keeps well-known movies, and learns a
"taste vector" (embedding) for every movie using Truncated SVD on the
user x movie rating matrix. The result is cached in data/model.npz so the
quiz itself starts instantly.

Run:  python preprocess.py
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

DATA_DIR = Path(__file__).parent / "data"
CACHE_PATH = DATA_DIR / "model.npz"

MIN_RATINGS_PER_MOVIE = 2000   # only movies people have actually heard of
MIN_RATINGS_PER_USER = 20      # ignore users with too little signal
N_COMPONENTS = 16              # size of each movie's taste vector (16 beat 32 in testing)
QUIZ_POOL_SIZE = 400           # most-rated movies eligible to appear in the quiz
PRIOR_WEIGHT = 500             # pseudo-ratings used for the Bayesian average


def main() -> None:
    t0 = time.time()
    matrix, movie_ids, stats = build_rating_matrix()

    # --- 6. Truncated SVD -> movie taste vectors ---------------------------
    print(f"Running Truncated SVD ({N_COMPONENTS} dimensions)...")
    emb, explained = svd_embeddings(matrix, N_COMPONENTS)
    print(f"  explained variance: {explained:.1%}")

    # --- 7. Attach titles / genres and save --------------------------------
    movies = pd.read_csv(DATA_DIR / "movies.csv").set_index("movieId")
    stats = stats.loc[movie_ids]
    titles = movies.loc[movie_ids, "title"].to_numpy()
    genres = movies.loc[movie_ids, "genres"].to_numpy()
    counts = stats["count"].to_numpy()

    # The quiz pool = the most-rated movies (the ones a user has likely seen).
    quiz_pool = np.argsort(-counts)[:QUIZ_POOL_SIZE]

    np.savez_compressed(
        CACHE_PATH,
        movie_ids=movie_ids,
        titles=titles.astype(str),
        genres=genres.astype(str),
        embeddings=emb.astype(np.float32),
        counts=counts,
        bayes_rating=stats["bayes"].to_numpy(np.float32),
        quiz_pool=quiz_pool,
    )
    print(f"Saved {len(movie_ids):,} movies to {CACHE_PATH} "
          f"(total {time.time() - t0:.0f}s)")


def svd_embeddings(matrix, n_components: int) -> tuple[np.ndarray, float]:
    """Truncated SVD -> one L2-normalised taste vector per movie."""
    svd = TruncatedSVD(n_components=n_components, n_iter=7, random_state=42)
    svd.fit(matrix)
    # components_ is (k, n_movies); scale by singular values so stronger
    # taste dimensions count more, then L2-normalise each movie vector.
    emb = (svd.components_ * svd.singular_values_[:, None]).T
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
    return emb, float(svd.explained_variance_ratio_.sum())


def build_rating_matrix():
    """Steps 1-5: load, filter and mean-centre ratings into a sparse matrix.

    Returns (user x movie CSR matrix, movie_ids in column order, per-movie stats).
    """
    t0 = time.time()

    # --- 1. Load ratings (only the columns we need, compact dtypes) -------
    print("Loading ratings.csv (32M rows, this takes a minute)...")
    ratings = pd.read_csv(
        DATA_DIR / "ratings.csv",
        usecols=["userId", "movieId", "rating"],
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32"},
    )
    print(f"  {len(ratings):,} ratings loaded in {time.time() - t0:.0f}s")

    # --- 2. Keep popular movies and active users --------------------------
    movie_counts = ratings["movieId"].value_counts()
    keep_movies = movie_counts[movie_counts >= MIN_RATINGS_PER_MOVIE].index
    ratings = ratings[ratings["movieId"].isin(keep_movies)]

    user_counts = ratings["userId"].value_counts()
    keep_users = user_counts[user_counts >= MIN_RATINGS_PER_USER].index
    ratings = ratings[ratings["userId"].isin(keep_users)]
    print(f"  kept {ratings['movieId'].nunique():,} movies, "
          f"{ratings['userId'].nunique():,} users, {len(ratings):,} ratings")

    # --- 3. Per-movie stats: count and Bayesian-average rating ------------
    # A Bayesian average pulls movies with few ratings toward the global mean,
    # so "quality" isn't dominated by noise.
    global_mean = ratings["rating"].mean()
    stats = ratings.groupby("movieId")["rating"].agg(["count", "mean"])
    stats["bayes"] = (stats["count"] * stats["mean"] + PRIOR_WEIGHT * global_mean) / (
        stats["count"] + PRIOR_WEIGHT
    )

    # --- 4. Mean-center each user's ratings --------------------------------
    # A 4-star from someone who gives everything 5 stars is a *negative* signal.
    ratings["centered"] = ratings["rating"] - ratings.groupby("userId")["rating"].transform("mean")

    # --- 5. Build the sparse user x movie matrix ---------------------------
    user_codes, _ = pd.factorize(ratings["userId"])
    movie_codes, movie_ids = pd.factorize(ratings["movieId"])
    matrix = csr_matrix(
        (ratings["centered"].to_numpy(np.float32), (user_codes, movie_codes)),
        shape=(user_codes.max() + 1, len(movie_ids)),
    )
    del ratings
    return matrix, np.asarray(movie_ids), stats


if __name__ == "__main__":
    main()
