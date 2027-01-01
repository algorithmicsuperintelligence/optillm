"""Offline tests for reading the verifier's scores in the prover-verifier game."""

from types import SimpleNamespace

import pytest

from optillm.pvg import inference_time_pv_game, verify_solutions


def reply(text):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
        usage=SimpleNamespace(completion_tokens=1),
    )


def verifier(*ratings):
    replies = iter(ratings)
    create = lambda **request: reply(next(replies))  # noqa: E731
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


@pytest.mark.parametrize(
    "rating, score",
    [
        ("Score: 8\nExplanation: fine", 8),
        ("Score: 7.5/10\nExplanation: fine", 7.5),
        ("**Score:** 8\n**Explanation:** fine", 8),
        ("**Score**: 8\n**Explanation**: fine", 8),
        ("**Score: 8**\nExplanation: fine", 8),
        ("Score: **8**\nExplanation: fine", 8),
        ("Score: [8]\nExplanation: [fine]", 8),
        ("**Score:** [7.5]\nExplanation: fine", 7.5),
        ("Score: none\nExplanation: 3 errors", 0),
        ("8 steps are wrong", 0),
    ],
)
def test_verifier_score(rating, score):
    scores, _ = verify_solutions(verifier(rating), "system", "question", ["solution"], "test-model")

    assert scores == [score]


def test_game_returns_the_best_scored_solution_when_scores_are_bold():
    def create(**request):
        system, user = (message["content"] for message in request["messages"])
        if "You are a verifier" in system:
            return reply("**Score:** 9" if "Solution: right" in user else "**Score:** 2")
        # Helpful and sneaky solutions, in the order the game asks for them
        texts = ["wrong", "right", "wrong"]
        return SimpleNamespace(
            choices=[reply(text).choices[0] for text in texts],
            usage=SimpleNamespace(completion_tokens=1),
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    solution, _ = inference_time_pv_game("system", "question", client, "test-model", num_rounds=1)

    assert solution == "right"
