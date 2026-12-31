from types import SimpleNamespace

import pytest

from optillm.plugins.genselect_plugin import parse_selection_response, run


def response(*texts):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text)) for text in texts],
        usage=SimpleNamespace(completion_tokens=1),
    )


@pytest.mark.parametrize("selection", [
    "BEST CANDIDATE: 3",
    "BEST CANDIDATE: [3]",
    "BEST CANDIDATE: Candidate 3",
    "BEST CANDIDATE: #3",
    "**BEST CANDIDATE:** 3",
    "**BEST CANDIDATE**: 3",
    "**BEST CANDIDATE: 3**",
    "**BEST CANDIDATE:** **Candidate 3**",
    "### BEST CANDIDATE:\n\n3",
    "## BEST CANDIDATE\n**3**",
])
def test_selection_is_read_however_it_is_formatted(selection):
    judgement = (
        "**COMPARISON:**\nCandidate 1 is short. Its reasoning: weak.\n\n"
        f"{selection}\n\n**REASONING:**\nIt is complete."
    )

    assert parse_selection_response(judgement, 4) == (2, "It is complete.")


def test_selection_is_not_read_from_the_thinking_block():
    judgement = "<think>Maybe BEST CANDIDATE: 1? No.</think>\nBEST CANDIDATE: 2\n\nREASONING:\nCorrect."

    assert parse_selection_response(judgement, 2) == (1, "Correct.")


@pytest.mark.parametrize("judgement", [
    "BEST CANDIDATE: 7",
    "BEST CANDIDATE: none of the 2",
    "I found the best candidate. 2 of them were close.",
])
def test_unusable_selection_defaults_to_the_first_candidate(judgement):
    assert parse_selection_response(judgement, 3)[0] == 0


def test_run_returns_the_candidate_the_judge_picked():
    def create(**kwargs):
        if kwargs.get("n"):
            return response("2 + 2 = 5", "2 + 2 = 4")
        return response("**COMPARISON:**\nThe first is wrong.\n\n**BEST CANDIDATE:** 2\n\n**REASONING:**\nCorrect.")

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    answer, tokens = run("system", "What is 2 + 2?", client, "model", {"num_candidates": 2})

    assert answer == "2 + 2 = 4"
    assert tokens == 2
