"""
Accuracy benchmark: replays each stage of the system's development on the
same simulated users and writes the results to accuracy_progression.txt.

Run:  python benchmark.py      (about a minute; needs data/model.npz)

How "accuracy" is measured
--------------------------
We can't ask real people, so each simulated user secretly loves one movie
(their "target"). Their true taste is that movie's vector in a separate,
richer 64-dimension model that the quiz never sees. When shown a pair, the
user picks whichever movie is closer to their target in that hidden space.
"Noisy" users also get random noise added, so they sometimes answer
inconsistently, the way real people do.

After 10 answers we compare the 10 recommendations to the user's true taste.
"""
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import recommender as R
from preprocess import build_rating_matrix, svd_embeddings

N_USERS = 500
N_QUESTIONS = 10
N_RECS = 10
NEIGHBOURS = 50          # a "hit" = a recommendation in the target's 50 closest movies
NOISE_FRACTION = 0.5     # noisy users: noise sd = this x typical preference gap
REPORT_PATH = Path(__file__).parent / "accuracy_progression.txt"


class RandomPairQuiz(R.QuizRecommender):
    """Early-stage variant: questions are random pairs from the quiz pool."""
    def next_pair(self):
        available = [i for i in self.quiz_pool if i not in self.shown]
        a, b = self.rng.choice(available, 2, replace=False)
        return int(a), int(b)


@contextmanager
def settings(quality_weight, model_weight):
    old = R.QUALITY_WEIGHT, R.MODEL_WEIGHT
    R.QUALITY_WEIGHT, R.MODEL_WEIGHT = quality_weight, model_weight
    try:
        yield
    finally:
        R.QUALITY_WEIGHT, R.MODEL_WEIGHT = old


def evaluate(stage, truth, targets, neighbours, noise_sd, embeddings):
    """Run every simulated user through one stage; return metric dict."""
    match, hits, distinct = [], [], set()
    for u, target in enumerate(targets):
        answer_rng = np.random.default_rng(10_000 + u)   # same user each stage
        taste = truth[target]

        if stage["kind"] == "random":
            recs = np.random.default_rng(u).choice(
                [i for i in range(len(truth)) if i != target], N_RECS, replace=False)
        else:
            cls = RandomPairQuiz if stage["kind"] == "random_pairs" else R.QuizRecommender
            engine = cls(seed=u)
            engine.emb = embeddings[stage["dims"]]
            engine.w = np.zeros(stage["dims"])
            with settings(stage["quality"], stage["blend"]):
                if stage["kind"] != "no_quiz":
                    for _ in range(N_QUESTIONS):
                        a, b = engine.next_pair()
                        gap = truth[a] @ taste - truth[b] @ taste
                        gap += answer_rng.normal(0, noise_sd) if noise_sd else 0
                        engine.record(*((a, b) if gap > 0 else (b, a)))
                engine.shown.add(int(target))   # the favourite itself is not a rec
                recs = [engine.titles.index(r.title) for r in engine.recommend(N_RECS)]

        recs = np.asarray(recs)
        match.append(float(np.mean(truth[recs] @ taste)))
        hits.append(np.isin(recs, neighbours[u]).mean())
        distinct.update(recs.tolist())
    match = np.array(match)
    return {
        "per_user": match,
        "match": match.mean(),
        "se": match.std(ddof=1) / np.sqrt(len(match)),
        "hits": 100 * float(np.mean(hits)),
        "variety": len(distinct),
    }


STAGES = [
    dict(name="0. No system (random movies)", kind="random",
         note="Floor: what you'd get by picking 10 movies at random."),
    dict(name="1. Best-rated films (no quiz)", kind="no_quiz", dims=16, quality=0.05, blend=0.7,
         note="Non-personal baseline: everyone gets the same top-rated list."),
    dict(name="2. + Quiz with taste vectors", kind="random_pairs", dims=32, quality=0.10, blend=1.0,
         note="Learn a taste vector from 10 answers (Bradley-Terry / logistic\n"
              "regression), with questions picked as random pairs."),
    dict(name="3. + Informative pair choice", kind="quiz", dims=32, quality=0.10, blend=1.0,
         note="Ask the pair the model is most unsure about, from two very\n"
              "different films. This was the first version actually built."),
    dict(name="4. + 16 dims instead of 32", kind="quiz", dims=16, quality=0.10, blend=1.0,
         note="Idea: fewer numbers to learn from only 10 answers. Result: no\n"
              "measurable accuracy change; kept because it is simpler and\n"
              "recommends a wider range of movies."),
    dict(name="5. + Smaller quality bonus", kind="quiz", dims=16, quality=0.05, blend=1.0,
         note="Quality bonus 0.10 -> 0.05, so it breaks ties instead of pulling\n"
              "every list toward the same acclaimed classics."),
    dict(name="6. + 70/30 blend (FINAL)", kind="quiz", dims=16, quality=0.05, blend=0.7,
         note="Mix in 30% 'similar to the films you picked, unlike the\n"
              "films you rejected'. No accuracy change; kept because it ties\n"
              "each recommendation to a film the user chose (the 'because\n"
              "you liked' line). This is the version main.py runs."),
]


def main() -> None:
    print("Building a 64-dimension 'ground truth' and a 32-dimension variant...")
    matrix, movie_ids, _ = build_rating_matrix()
    truth, _ = svd_embeddings(matrix, 64)
    emb32, _ = svd_embeddings(matrix, 32)

    cache = np.load(R.CACHE_PATH)
    if not np.array_equal(cache["movie_ids"], movie_ids):
        raise RuntimeError("Cache is out of date - rerun `python preprocess.py`.")
    embeddings = {16: cache["embeddings"], 32: emb32.astype(np.float32)}

    targets = np.random.default_rng(123).choice(len(truth), N_USERS, replace=False)
    neighbours = [np.argsort(-(truth @ truth[t]))[1:NEIGHBOURS + 1] for t in targets]

    # Calibrate noise to the typical size of a preference gap.
    rng = np.random.default_rng(7)
    pool = cache["quiz_pool"]
    a, b = rng.choice(pool, 2000), rng.choice(pool, 2000)
    gaps = np.einsum("ij,ij->i", truth[a] - truth[b], truth[rng.choice(targets, 2000)])
    noise_sd = NOISE_FRACTION * gaps.std()
    flip_rate = np.mean(np.abs(gaps) < np.abs(rng.normal(0, noise_sd, 2000))) / 2

    results = {}
    for stage in STAGES:
        print(f"  {stage['name']}")
        results[stage["name"]] = (
            evaluate(stage, truth, targets, neighbours, 0.0, embeddings),
            evaluate(stage, truth, targets, neighbours, noise_sd, embeddings),
        )
    write_report(results, flip_rate)
    print(f"Wrote {REPORT_PATH}")


def write_report(results, flip_rate) -> None:
    w = 31
    lines = [
        "MOVIE QUIZ RECOMMENDER - HOW ACCURACY IMPROVED WITH EACH ADDITION",
        "=" * 78,
        "",
        "SUMMARY",
        "  Almost all of the improvement comes from the quiz itself: taste match",
        "  goes from about 0 (random or one-size-fits-all lists) to about 0.43.",
        "  Choosing informative pairs and shrinking the quality bonus each added a",
        "  small but real gain. The other two changes made no measurable",
        "  difference to accuracy and were kept for other reasons (see below).",
        "",
        "HOW THIS WAS MEASURED",
        f"  {N_USERS} simulated users each secretly love one movie. Their true taste is",
        "  that movie's vector in a hidden 64-dimension model the quiz never sees.",
        f"  Each user answers {N_QUESTIONS} quiz questions, then gets {N_RECS} recommendations.",
        "  Every stage is tested on exactly the same users.",
        "",
        "  Consistent user: always picks the film closer to their true taste.",
        f"  Noisy user:      random noise added; roughly {flip_rate:.0%} of answers go 'wrong',",
        "                   which is closer to how real people answer.",
        "",
        "METRICS",
        "  Taste match: average similarity (cosine, -1 to 1) between the user's true",
        "               taste and the 10 recommendations. Higher is better.",
        f"  Hits:        % of recommendations among the {NEIGHBOURS} movies (out of 2,886)",
        "               closest to the user's favourite. Higher is better.",
        "  Variety:     how many different movies were recommended across all",
        f"               {N_USERS} users. Higher = less one-size-fits-all.",
        f"  (+/-) is the standard error; differences smaller than about 2x that",
        "  are within noise.",
        "",
        "RESULTS",
        "",
        f"{'':{w}}{'--- consistent users ---':^26}  {'------ noisy users ------':^26}",
        f"{'Stage':{w}}{'Match':>13}{'Hits':>7}{'Var':>6}  {'Match':>13}{'Hits':>7}{'Var':>6}",
        "-" * (w + 54),
    ]
    for name, (c, n) in results.items():
        lines.append(
            f"{name:{w}}"
            f"{c['match']:>7.3f}+/-{c['se']:.2f}{c['hits']:>6.1f}%{c['variety']:>6}  "
            f"{n['match']:>7.3f}+/-{n['se']:.2f}{n['hits']:>6.1f}%{n['variety']:>6}"
        )
    lines += [
        "", "",
        "STEP-BY-STEP CHANGE (noisy users, the realistic case)",
        "  Each change is compared user-by-user against the previous stage (a",
        "  paired comparison, much more precise than comparing the averages above).",
        "  REAL GAIN / REAL LOSS = the change is more than 2 standard errors from",
        "  zero; otherwise it is reported as WITHIN NOISE.",
        "",
    ]
    prev = None
    for stage in STAGES:
        n = results[stage["name"]][1]
        delta = ""
        if prev is not None:
            diff = n["per_user"] - prev["per_user"]
            se = diff.std(ddof=1) / np.sqrt(len(diff))
            verdict = ("REAL GAIN" if diff.mean() > 2 * se else
                       "REAL LOSS" if diff.mean() < -2 * se else "WITHIN NOISE")
            delta = (f"\n    -> match {diff.mean():+.3f} (+/-{se:.3f}), "
                     f"hits {n['hits'] - prev['hits']:+.1f} pts   [{verdict}]")
        lines.append(f"{stage['name']}{delta}")
        lines += ["    " + s for s in stage["note"].split("\n")]
        lines.append("")
        prev = n
    lines += [
        "CAVEATS",
        "  * The benchmark rewards taste match only. It cannot tell whether a film is",
        "    actually good, so it can't show the full value of the quality bonus,",
        "    which is why some bonus was kept rather than set to zero.",
        "  * Simulated users are a stand-in for real people. Use these numbers to",
        "    compare versions, not as a promise of real-world accuracy.",
        "  * Regenerate this file with:  python benchmark.py",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
