from pprint import pprint

from app.llm.text_to_sql import generate_baseline_sql


TEST_QUESTIONS = [
    "Show all active projects ordered by approved budget.",
    (
        "Which materials were delivered late for "
        "Project Alpha Refinery Expansion?"
    ),
    (
        "Which vendor has the highest performance rating?"
    ),
]


def test_baseline() -> None:
    for index, question in enumerate(
        TEST_QUESTIONS,
        start=1,
    ):
        print("\n" + "=" * 80)
        print(f"QUESTION {index}")
        print(question)
        print("=" * 80)

        result = generate_baseline_sql(question)

        pprint(result)


if __name__ == "__main__":
    test_baseline()