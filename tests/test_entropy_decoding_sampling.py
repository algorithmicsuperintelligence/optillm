"""Offline regression tests for entropy metrics and sampling filters."""

import pytest
import torch

from optillm.entropy_decoding import _sample, calculate_attention_metrics


def sampled_tokens(probs, num_samples=2000, **kwargs):
    logits = probs.log().view(1, 1, -1)
    generator = torch.Generator().manual_seed(0)
    return {
        _sample(logits, generator=generator, **kwargs).item()
        for _ in range(num_samples)
    }


def test_top_p_keeps_the_most_likely_token():
    # The 39 less likely tokens together exceed top_p.
    probs = torch.tensor([0.05] + [0.95 / 39] * 39)

    tokens = sampled_tokens(probs, temperature=1.0, top_p=0.9, top_k=40)

    assert 0 in tokens
    # The nucleus keeps tokens until those before them exceed 0.9: 36 of 40.
    # The 39 tail tokens tie, so which of them survive depends on the platform.
    assert len(tokens) == 36


def test_min_p_removes_unlikely_tokens():
    probs = torch.tensor([0.5, 0.3] + [0.2 / 20] * 20)

    tokens = sampled_tokens(probs, temperature=1.0, top_p=1.0, top_k=22, min_p=0.1)

    assert tokens == {0, 1}


@pytest.mark.parametrize("weights", [
    [[1.0, 0.0], [0.5, 0.5]],
    [[0.0, 0.0], [0.0, 0.0]],
    [[1.0, 2 ** -24], [0.5, 0.5]],
    torch.softmax(torch.tensor([[1.0, 2.0], [3.0, 1.0]]), dim=-1).tolist(),
])
def test_fp16_attention_metrics_match_full_precision(weights):
    attention = torch.tensor([[weights]], dtype=torch.float16)
    original = attention.clone()

    metrics = calculate_attention_metrics(attention)
    reference = calculate_attention_metrics(attention.double())

    for name, value in metrics.items():
        assert torch.isfinite(value).all()
        torch.testing.assert_close(value.double(), reference[name], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(attention, original, rtol=0, atol=0)
