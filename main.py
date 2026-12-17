"""
Movie recommendation quiz.

Answer 10 "which do you like more?" questions, get 10 recommendations.

Run:  python main.py
(First time only: python preprocess.py)
"""
from recommender import QuizRecommender

NUM_QUESTIONS = 10
MAX_PAIRS_SHOWN = 30      # safety stop if the user skips a lot
NUM_RECOMMENDATIONS = 10


def ask(prompt: str, valid: set[str]) -> str:
    while True:
        answer = input(prompt).strip().lower()
        if answer in valid:
            return answer
        print(f"  Please type one of: {', '.join(sorted(valid))}")


def run_quiz(engine: QuizRecommender) -> None:
    answered = shown = 0
    while answered < NUM_QUESTIONS and shown < MAX_PAIRS_SHOWN:
        a, b = engine.next_pair()
        shown += 1
        print(f"\nQuestion {answered + 1}/{NUM_QUESTIONS} - which do you like more?")
        print(f"  [1] {engine.titles[a]}   ({engine.genres[a]})")
        print(f"  [2] {engine.titles[b]}   ({engine.genres[b]})")
        choice = ask("  1 / 2 / s = haven't seen one / q = finish early: ",
                     {"1", "2", "s", "q"})
        if choice == "q":
            break
        if choice == "s":
            engine.skip(a, b)
            continue
        winner, loser = (a, b) if choice == "1" else (b, a)
        engine.record(winner, loser)
        answered += 1


def show_recommendations(engine: QuizRecommender) -> None:
    if not engine.winners:
        print("\nNo answers recorded, so here are some of the best-rated well-known films:")
    else:
        print(f"\nBased on your {len(engine.winners)} answers, you might enjoy:\n")
    for rank, rec in enumerate(engine.recommend(NUM_RECOMMENDATIONS), 1):
        print(f"{rank:>2}. {rec.title}")
        print(f"     {rec.genres}")
        if rec.because:
            print(f"     because you liked: {rec.because}")


def main() -> None:
    print("=" * 60)
    print(" MOVIE MATCHUP - pick your favourite, get recommendations")
    print("=" * 60)
    engine = QuizRecommender()
    try:
        run_quiz(engine)
    except (KeyboardInterrupt, EOFError):
        print("\n(quiz ended early)")
    show_recommendations(engine)


if __name__ == "__main__":
    main()
