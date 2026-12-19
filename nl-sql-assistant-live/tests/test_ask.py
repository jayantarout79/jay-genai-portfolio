import sys
from pathlib import Path

import pandas as pd

# Make project files available when running tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from step1_db import load_names
from step3_ask import Answer, ask


class FakeLLM:
    # Return predefined replies without calling Gemini.
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)

        if not self.replies:
            raise AssertionError("Unexpected AI call.")

        return self.replies.pop(0)


def test_balasore_count():
    # Balasore students have marks recorded for two semesters.
    sql = """
        SELECT COUNT(DISTINCT m.semester) AS total_semesters
        FROM marks m
        JOIN students s ON m.student_id = s.student_id
        JOIN colleges c ON s.college_id = c.college_id
        WHERE c.district = 'Balasore'
    """

    llm = FakeLLM([
        sql,
        "Balasore students have marks recorded for 2 semesters."
    ])

    answer = ask(
        "How many distinct semesters have marks in Balasore?",
        llm
    )

    assert isinstance(answer, Answer)
    assert answer.ok is True
    assert isinstance(answer.table, pd.DataFrame)
    assert len(answer.table) == 1
    assert answer.table.iloc[0]["total_semesters"] == 2
    assert "2" in answer.text
    assert len(llm.prompts) == 2


def test_two_calls_on_success():
    llm = FakeLLM([
        "SELECT COUNT(*) AS total_students FROM students",
        "There are 64 students."
    ])

    answer = ask("How many students are there?", llm)

    assert answer.ok is True
    assert len(llm.prompts) == 2
    assert answer.table.iloc[0]["total_students"] == 64
    assert answer.text == "There are 64 students."

    # Confirm that the second prompt contains database results.
    assert "total_students" in llm.prompts[1]
    assert "64" in llm.prompts[1]


def test_cannot_answer():
    llm = FakeLLM([
        "CANNOT_ANSWER"
    ])

    answer = ask(
        "What is the current temperature in Odisha?",
        llm
    )

    assert answer.ok is False
    assert answer.text
    assert answer.sql == ""
    assert answer.table.empty

    # No explanation call is needed.
    assert len(llm.prompts) == 1


def test_blocked_delete():
    llm = FakeLLM([
        "DELETE FROM marks"
    ])

    answer = ask("Delete all marks.", llm)

    assert answer.ok is False
    assert answer.text.startswith("Blocked: ")
    assert "DELETE" in answer.text
    assert answer.sql == "DELETE FROM marks"
    assert answer.table.empty

    # Unsafe SQL must not reach the explanation step.
    assert len(llm.prompts) == 1


def test_private_name_scrubbing():
    # Load a fictional private name without printing it.
    names = load_names()

    assert bool(names), "The sample database has no student names."

    private_name = names[0]

    llm = FakeLLM([
        "SELECT student_id, name FROM students LIMIT 1",
        f"{private_name.upper()} appears in the result."
    ])

    question = f"Show student details for {private_name.lower()}."

    answer = ask(question, llm)

    assert answer.ok is True
    assert len(llm.prompts) == 2

    # Check both prompts without exposing names on failure.
    first_prompt_safe = all(
        name.casefold() not in llm.prompts[0].casefold()
        for name in names
    )

    second_prompt_safe = all(
        name.casefold() not in llm.prompts[1].casefold()
        for name in names
    )

    reply_safe = all(
        name.casefold() not in answer.text.casefold()
        for name in names
    )

    table_safe = all(
        name.casefold() not in answer.table.to_csv(
            index=False
        ).casefold()
        for name in names
    )

    assert first_prompt_safe, "Private name found in first prompt."
    assert second_prompt_safe, "Private name found in second prompt."
    assert reply_safe, "Private name found in AI explanation."
    assert table_safe, "Private name found in result table."

    # Confirm that private names were replaced.
    assert "[hidden]" in llm.prompts[0]
    assert "[hidden]" in llm.prompts[1]
    assert "[hidden]" in answer.text

    # Confirm that the table contains anonymous student labels.
    assert answer.table.iloc[0]["name"].startswith("Student ")


def test_explanation_failure_preserves_results():
    class FailingExplanationLLM:
        def __init__(self):
            self.calls = 0

        def __call__(self, prompt: str) -> str:
            self.calls += 1

            if self.calls == 1:
                return "SELECT COUNT(*) AS total_students FROM students"

            raise RuntimeError("Simulated AI failure.")

    llm = FailingExplanationLLM()

    answer = ask("How many students are there?", llm)

    assert answer.ok is True
    assert llm.calls == 2
    assert answer.sql
    assert answer.text
    assert answer.table.iloc[0]["total_students"] == 64
    assert "Simulated AI failure" not in answer.text


# These tests use the existing seeded sample database.
# No Gemini requests or API keys are required.
# Run locally with:
# python -m pytest tests/test_ask.py -v