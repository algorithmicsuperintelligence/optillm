"""Equivalence and regression tests for CoT-decoding confidence scoring and path aggregation."""

import types

import pytest
import torch

from optillm.cot_decoding import (
    aggregate_paths_based_on_scores,
    calculate_confidence,
    cot_decode,
)


def _reference_confidence(logits, answer_ids):
    confidence_sum = 0.0
    valid_tokens = 0
    for t, _ in enumerate(answer_ids):
        if t >= len(logits):
            break
        token_logits = logits[t]
        probs = torch.softmax(token_logits, dim=-1)
        if probs.size(-1) > 1:
            row = probs[-1] if probs.ndim >= 2 else probs
            top_2_probs, _ = torch.topk(row, min(2, row.size(-1)))
            if top_2_probs.numel() > 1:
                confidence_sum += (top_2_probs[0] - top_2_probs[1]).item()
            else:
                confidence_sum += 1.0
        else:
            confidence_sum += 1.0
        valid_tokens += 1
    return confidence_sum / valid_tokens if valid_tokens > 0 else 0.0


@pytest.mark.parametrize("vocab_size", [1, 2, 16, 4096])
def test_calculate_confidence_matches_softmax_reference_1d_2d_and_stacked(vocab_size):
    torch.manual_seed(31)
    answer_ids = torch.tensor([1, 2, 3, 4, 5])
    for shape in ((vocab_size,), (1, vocab_size), (4, vocab_size)):
        scores = [torch.randn(*shape) for _ in range(5)]
        # Also test exact ties and near-ties
        tied = torch.zeros(*shape)
        scores_tied = [tied] + scores[1:]

        for seq in (scores, scores_tied, scores[:3], []):
            expected = _reference_confidence(seq, answer_ids)
            actual = calculate_confidence(seq, answer_ids)
            assert actual == pytest.approx(expected, rel=1e-5, abs=1e-6)

    # Stacked 2D tensor [T, V] fast path matches reference
    if vocab_size > 1:
        stacked = torch.randn(5, vocab_size)
        expected = _reference_confidence([stacked[i] for i in range(5)], answer_ids)
        assert calculate_confidence(stacked, answer_ids) == pytest.approx(expected, rel=1e-5, abs=1e-6)


def test_calculate_confidence_near_tie_precision_and_fp16():
    # Exact near-tie where expm1 preserves precision
    logits = [torch.tensor([10.0, 10.0 - 1e-6, 0.0, 0.0])]
    ans = torch.tensor([0])
    val = calculate_confidence(logits, ans)
    ref = _reference_confidence([l.double() for l in logits], ans)
    assert val == pytest.approx(ref, rel=1e-4, abs=1e-8)

    # float16 (uses 2max + logsumexp path)
    logits16 = [torch.randn(1, 128, dtype=torch.float16) for _ in range(3)]
    val16 = calculate_confidence(logits16, torch.tensor([1, 2, 3]))
    ref16 = _reference_confidence(logits16, torch.tensor([1, 2, 3]))
    assert val16 == pytest.approx(ref16, rel=1e-3, abs=1e-4)


def test_aggregate_paths_and_cot_decode_edge_cases():
    assert aggregate_paths_based_on_scores([]) == ("", 0.0)
    assert aggregate_paths_based_on_scores([("a", 0.4), ("b", 0.7), ("a", 0.5)]) == ("a", pytest.approx(0.9))

    class _Tokenizer:
        eos_token_id = 0
        pad_token_id = None
        chat_template = None

        def encode(self, text, return_tensors="pt"):
            return torch.tensor([[1, 2]], dtype=torch.long)

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(int(x)) for x in ids if not (skip_special_tokens and int(x) == 0))

    class _Model:
        def to(self, _dev):
            return self

        def __call__(self, input_ids, attention_mask=None):
            # Vocab size = 3; token 2 has highest logit, token 1 second
            return types.SimpleNamespace(logits=torch.tensor([[[1.0, 3.0, 6.0]]]))

        def generate(self, input_ids, attention_mask=None, **kwargs):
            scores = (torch.tensor([[1.0, 3.0, 6.0]]), torch.tensor([[0.5, 0.5, 0.5]]))
            return types.SimpleNamespace(sequences=input_ids, scores=scores)

    # k > vocab_size must clamp cleanly instead of raising RuntimeError
    text, conf = cot_decode(_Model(), _Tokenizer(), [{"role": "user", "content": "hi"}], k=10, aggregate_paths=True)
    assert isinstance(text, str) and conf > 0

    # k == 0 must return ("", 0.0) instead of crashing in max(paths)
    assert cot_decode(_Model(), _Tokenizer(), [{"role": "user", "content": "hi"}], k=0) == ("", 0.0)
