"""
Recommendation engine for the "which movie do you like more?" quiz.

How it works
------------
* Every movie has a taste vector e (from preprocess.py).
* The user has an unknown taste vector w. We assume
      P(user prefers A over B) = sigmoid(w . (e_A - e_B))      (Bradley-Terry)
* Each answer is one training example; w is fit with L2-regularised
  logistic regression on the difference vectors.
* The next pair is the one that is most informative: the two movies are far
  apart in taste space AND the current model is unsure which one wins.
* Recommendations = movies whose vectors best match w, with a small bonus
  for being well rated overall.
"""
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CACHE_PATH = Path(__file__).parent / "data" / "model.npz"

L2_PENALTY = 1.0         # how strongly to keep w small when data is scarce
QUALITY_WEIGHT = 0.05    # small tie-breaking bonus per std-dev of Bayesian-average rating
CANDIDATE_PAIRS = 400    # random pairs scored when choosing the next question
MODEL_WEIGHT = 0.7       # blend: 70% learned taste vector, 30% similarity to picks


def pretty_title(raw: str) -> str:
    """'Matrix, The (1999)' -> 'The Matrix (1999)'."""
    return re.sub(r"^(.+?), (The|A|An)( \(.*)$", r"\2 \1\3", raw)


@dataclass
class Recommendation:
    title: str
    genres: str
    score: float
    because: str  # the quiz winner most similar to this movie


class QuizRecommender:
    def __init__(self, cache_path: Path = CACHE_PATH, seed: int | None = None):
        if not cache_path.exists():
            raise FileNotFoundError(
                f"{cache_path} not found - run `python preprocess.py` first."
            )
        data = np.load(cache_path)
        self.titles = [pretty_title(t) for t in data["titles"]]
        self.genres = [g.replace("|", ", ") for g in data["genres"]]
        self.emb = data["embeddings"]
        q = data["bayes_rating"]
        self.quality_z = (q - q.mean()) / q.std()
        self.quiz_pool = data["quiz_pool"]

        self.rng = np.random.default_rng(seed)
        self.w = np.zeros(self.emb.shape[1], dtype=np.float64)
        self.diffs: list[np.ndarray] = []   # e_winner - e_loser per answer
        self.winners: list[int] = []
        self.losers: list[int] = []
        self.shown: set[int] = set()

    # ------------------------------------------------------------------ quiz
    def next_pair(self) -> tuple[int, int]:
        """Pick the most informative unseen pair from the quiz pool."""
        available = np.array([i for i in self.quiz_pool if i not in self.shown])
        if len(available) < 2:
            raise RuntimeError("Quiz pool exhausted.")
        a = self.rng.choice(available, CANDIDATE_PAIRS)
        b = self.rng.choice(available, CANDIDATE_PAIRS)
        mask = a != b
        a, b = a[mask], b[mask]

        d = self.emb[a] - self.emb[b]
        distance = np.linalg.norm(d, axis=1)        # how different the films are
        p = 1 / (1 + np.exp(-(d @ self.w)))          # model's prediction A wins
        uncertainty = 4 * p * (1 - p)                # 1 when 50/50, ->0 when sure
        best = int(np.argmax(distance * uncertainty))
        return int(a[best]), int(b[best])

    def record(self, winner: int, loser: int) -> None:
        """Store an answer and refit the user's taste vector."""
        self.shown.update((winner, loser))
        self.diffs.append(self.emb[winner] - self.emb[loser])
        self.winners.append(winner)
        self.losers.append(loser)
        self._fit()

    def skip(self, a: int, b: int) -> None:
        """User hasn't seen these - don't ask about them again, learn nothing."""
        self.shown.update((a, b))

    def _fit(self, iters: int = 300, lr: float = 0.5) -> None:
        """Gradient descent on L2-regularised logistic loss (all labels = 1)."""
        X = np.array(self.diffs, dtype=np.float64)
        w = self.w.copy()
        for _ in range(iters):
            p = 1 / (1 + np.exp(-(X @ w)))
            grad = -X.T @ (1 - p) / len(X) + L2_PENALTY * w / len(X)
            w -= lr * grad
        self.w = w

    # -------------------------------------------------------- recommendations
    def recommend(self, n: int = 10) -> list[Recommendation]:
        norm = np.linalg.norm(self.w)
        if norm > 0:
            # (a) global taste: how well each movie matches the learned vector
            taste = self.emb @ (self.w / norm)
            # (b) concrete taste: close to a movie you picked, away from rejects
            near_winner = (self.emb @ self.emb[self.winners].T).max(axis=1)
            near_loser = (self.emb @ self.emb[self.losers].T).max(axis=1)
            similar = near_winner - 0.5 * near_loser
            taste = MODEL_WEIGHT * taste + (1 - MODEL_WEIGHT) * similar
        else:
            taste = np.zeros(len(self.emb))   # no answers: fall back to quality
        scores = taste + QUALITY_WEIGHT * self.quality_z
        scores[list(self.shown)] = -np.inf          # never recommend quiz movies

        recs = []
        for i in np.argsort(-scores)[:n]:
            because = ""
            if self.winners:
                sims = self.emb[self.winners] @ self.emb[i]
                because = self.titles[self.winners[int(np.argmax(sims))]]
            recs.append(Recommendation(self.titles[i], self.genres[i],
                                       float(scores[i]), because))
        return recs
