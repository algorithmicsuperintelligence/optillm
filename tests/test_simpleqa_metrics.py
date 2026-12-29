"""SimpleQA script: reading the grader's reply, and the scores built from it."""
import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_simpleqa_benchmark.py"


@pytest.fixture
def simpleqa(monkeypatch):
    try:
        import pandas  # noqa: F401
    except ImportError:  # in the eval extra, only used for the CSV summary
        monkeypatch.setitem(sys.modules, "pandas", MagicMock())
    spec = importlib.util.spec_from_file_location("eval_simpleqa_benchmark", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def evaluator(simpleqa, tmp_path, monkeypatch):
    monkeypatch.setattr(simpleqa, "OpenAI", MagicMock())  # no real client; see client() below
    return simpleqa.SimpleQAEvaluator(
        "model", "none", cache_dir=str(tmp_path / "cache"), output_dir=str(tmp_path / "results")
    )


def client(replies):
    """A stand-in for the OpenAI client that gives these replies in order."""
    replies = iter(replies)

    def create(**kwargs):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


# correct, incorrect, not attempted, not graded -> accuracy %, correct given attempted %, F1
@pytest.mark.parametrize("counts, accuracy, given_attempted, f1", [
    ((30, 70, 0, 0), 30, 30, 0.3),         # the paper's own example
    ((40, 40, 20, 0), 40, 50, 4 / 9),      # 2 * 0.5 * 0.4 / 0.9
    ((100, 0, 0, 0), 100, 100, 1),
    ((0, 100, 0, 0), 0, 0, 0),
    ((0, 0, 100, 0), 0, 0, 0),
    ((0, 0, 0, 100), 0, 0, 0),
    ((40, 40, 20, 25), 32, 50, 16 / 41),   # ungraded stay in the total: 2 * 0.5 * 0.32 / 0.82
])
def test_scores(evaluator, counts, accuracy, given_attempted, f1):
    names = ("correct", "incorrect", "not_attempted", "not_graded")
    evaluator.metrics.update(zip(names, counts), total_processed=sum(counts))

    metrics = evaluator.calculate_metrics()

    assert metrics["accuracy"] == pytest.approx(accuracy)
    assert metrics["correct_given_attempted"] == pytest.approx(given_attempted)
    assert metrics["f1_score"] == pytest.approx(f1)
    assert metrics["not_graded"] == counts[3]


@pytest.mark.parametrize("reply, grade", [
    # a letter or a word, alone or after a label
    ("A", "CORRECT"),
    ("(B)", "INCORRECT"),
    ("**C**", "NOT_ATTEMPTED"),
    ("CORRECT", "CORRECT"),
    ("Incorrect.", "INCORRECT"),
    ("NOT ATTEMPTED", "NOT_ATTEMPTED"),
    ("B) INCORRECT - The gold answer is Paris.", "INCORRECT"),
    ("Answer: B", "INCORRECT"),
    ("**Grade:** A", "CORRECT"),
    ("As the response names another city, the grade is B.", "INCORRECT"),
    ("<think>A or B?</think>B", "INCORRECT"),
    # no grade
    ("", "NOT_GRADED"),
    ("A response that contradicts the gold answer.", "NOT_GRADED"),
    ("As the response contradicts the gold answer: B", "NOT_GRADED"),
    ("Correct answer: Paris", "NOT_GRADED"),
    ("<think>\nA) CORRECT would need the year", "NOT_GRADED"),
    # more than one grade
    ("A or B", "NOT_GRADED"),
    ("A/B", "NOT_GRADED"),
    ("A, B", "NOT_GRADED"),
    ("A) INCORRECT", "NOT_GRADED"),
    ("A. The response matches.\n\nGrade: B", "NOT_GRADED"),
    ("A) CORRECT - ...\nB) INCORRECT - ...\nC) NOT_ATTEMPTED - ...", "NOT_GRADED"),
])
def test_grader_reply(evaluator, reply, grade):
    evaluator.grader_client = client([reply])

    assert evaluator.grade_response("question", "gold", "response") == grade


@pytest.mark.parametrize("letter, grade", [
    ("A", "CORRECT"), ("B", "INCORRECT"), ("C", "NOT_ATTEMPTED"),
])
def test_explanation_does_not_change_a_leading_grade(evaluator, letter, grade):
    explanations = [
        "The response names Samuel C. Ting.", "C. S. Lewis is the gold answer.",
        "The gold answer is B. B. King.", "Correct answer: Paris.", "A correct response would name Paris.",
        "It gives no incorrect facts.", "The gold answer is vitamin C", "The response says 20 °C.",
    ]
    replies = [letter + mark + text for text in explanations
               for mark in (". ", ") ", ": ", ", ", " - ", " — ", "\n", "\n\n")]
    replies += [f"{letter} because the city is right", f"{letter} The response names Paris."]
    evaluator.grader_client = client(replies)

    assert {r for r in replies if evaluator.grade_response("q", "gold", r) != grade} == set()


def test_from_grader_replies_to_metrics_file(simpleqa, evaluator, tmp_path, monkeypatch, capsys):
    grader = ["A", "CORRECT", "Grade: B", "INCORRECT", "C", "A or B", TimeoutError("grader")]
    answers = ["answer"] * len(grader) + [ConnectionError("model")]
    with open(tmp_path / "cache" / "simple_qa_test_set.csv", "w", newline="") as f:
        csv.writer(f).writerows([["problem", "answer"]] + [["question", "gold"]] * len(answers))
    evaluator.optillm_client = client(answers)
    evaluator.grader_client = client(grader)
    monkeypatch.setattr(simpleqa, "SimpleQAEvaluator", lambda **kwargs: evaluator)
    monkeypatch.setattr(sys, "argv", ["eval_simpleqa_benchmark.py"])

    simpleqa.main()

    (metrics_file,) = (tmp_path / "results").rglob("*_metrics.json")
    metrics = json.loads(metrics_file.read_text())
    counts = ("total_questions", "correct", "incorrect", "not_attempted", "not_graded", "errors")
    assert [metrics[name] for name in counts] == [8, 2, 2, 1, 2, 1]
    assert metrics["accuracy"] == pytest.approx(25)       # 2 of 8
    assert metrics["f1_score"] == pytest.approx(1 / 3)    # 2 * 0.5 * 0.25 / 0.75
    assert "Not Graded: 2" in capsys.readouterr().out
