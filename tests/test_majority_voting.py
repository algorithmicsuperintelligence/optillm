"""Tests for how the majority voting plugin reads and counts answers. No server or model is needed."""
from types import SimpleNamespace

import pytest

from optillm.plugins import majority_voting_plugin as plugin


@pytest.mark.parametrize('response, expected', [
    ('So we get\n\\[\n\\boxed{42}\n\\]', '42'),
    ('It is $\\boxed{\\frac{1}{2}}$.', '\\frac{1}{2}'),
    ('First \\boxed{3}, but with the correction \\boxed{4}', '4'),
    ('The answer is $\\boxed{42}$.', '42'),
    ('<think>\\boxed{1}</think>\\boxed{2}', '2'),
    # Without a complete box the other patterns still apply
    ('\\boxed{}\nAnswer: 7', '7'),
    ('Answer: 7 or \\boxed{7', '7 or \\boxed{7'),
    ('Answer: 7', '7'),
])
def test_extract_final_answer(response, expected):
    assert plugin.extract_final_answer(response) == expected


def test_boxed_answers_with_different_reasoning_are_counted_together():
    replies = ['Guessing.\n\\[\\boxed{5}\\]', 'Add 2 and 2 to get \\boxed{4}', 'Since 2 + 2 = 4: $\\boxed{4}$']
    choices = [SimpleNamespace(message=SimpleNamespace(content=reply)) for reply in replies]
    response = SimpleNamespace(choices=choices, usage=SimpleNamespace(completion_tokens=30))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: response)))
    text, tokens = plugin.run('', 'What is 2 + 2?', client, 'model', {'k': 3})
    assert text == replies[1]
    assert tokens == 30
