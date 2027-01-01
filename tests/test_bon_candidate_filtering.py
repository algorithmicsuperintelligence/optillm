from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from optillm.bon import best_of_n_sampling, parse_rating


def response(*choices):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=reason)
            for text, reason in choices
        ],
        usage=SimpleNamespace(completion_tokens=1),
    )


@pytest.mark.parametrize(
    "invalid_text, reason", [("incomplete answer", "length"), ("   ", "stop")]
)
def test_batched_invalid_candidates_are_never_sent_to_judge(invalid_text, reason):
    rated = []

    def create(**kwargs):
        if kwargs.get("n") == 2:
            return response((invalid_text, reason), ("complete answer", "stop"))
        candidate = kwargs["messages"][-2]["content"]
        rated.append(candidate)
        return response(("10" if candidate == invalid_text else "8", "stop"))

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    answer, tokens = best_of_n_sampling("system", "question", client, "model", n=2)

    assert answer == "complete answer"
    assert rated == ["complete answer"]
    assert tokens == 2


def test_all_invalid_batch_uses_existing_sequential_fallback():
    create = Mock(
        side_effect=[
            response(("partial", "length")),
            response(("complete answer", "stop")),
            response(("9", "stop")),
        ]
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    answer, tokens = best_of_n_sampling("system", "question", client, "model", n=1)

    assert answer == "complete answer"
    assert "n" not in create.call_args_list[1].kwargs
    assert tokens == 3


@pytest.mark.parametrize(
    "text, rating",
    [
        ("9", 9),
        (" 8.5\n", 8.5),
        ("10", 10),
        ("9/10", 9),
        ("**9/10**", 9),
        ("9 out of 10", 9),
        ("8.5 / 10.0", 8.5),
        ("9/10 - correct and clear", 9),
        ("9/10. Correct and clear.", 9),
        ("Rating: 9", 9),
        ("**Rating:** 9", 9),
        ("My overall rating is 9.", 9),
        ("score = 7, because it is short", 7),
        ("9.", 9),
        ("9\n\nCorrect and clear.", 9),
        ("9.\n\nCorrect and clear.", 9),
        ("<think>At first 3, no: 4/10.</think>\n\n9", 9),
        ("It is a 2. Better: 9.\n</think>\n9/10", 9),
        ("<think>It prints </think> too early.</think>9", 9),
    ],
)
def test_rating_is_read(text, rating):
    assert parse_rating(text) == rating


@pytest.mark.parametrize(
    "text",
    [
        "",
        "I cannot rate this.",
        "3 errors, so a low rating",
        "1. Relevance: 9\n2. Coherence: 8",
        "90/100",
        "4/5",
        "4 out of 5",
        "Rating: 90%",
        "Rating: 4/5",
        "Rating: 8-9",
        "Rating: 8,5",
        "9/100",
        "<think>9/10</think>",
    ],
)
def test_unclear_rating_is_not_guessed(text):
    assert parse_rating(text) is None


@pytest.mark.parametrize(
    "ratings",
    [
        ("4", "9/10", "3"),
        ("Rating: 4", "Rating: 9", "Rating: 3"),
        ("<think>Weak.</think>4", "<think>Right.</think>9", "<think>Off.</think>3"),
        ("no idea", "9", "3"),
    ],
)
def test_highest_rated_answer_is_returned(ratings):
    judge = iter(ratings)

    def create(**kwargs):
        if kwargs.get("n") == 3:
            return response(("first", "stop"), ("second", "stop"), ("third", "stop"))
        return response((next(judge), "stop"))

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    answer, tokens = best_of_n_sampling("system", "question", client, "model", n=3)

    assert answer == "second"
    assert tokens == 4
