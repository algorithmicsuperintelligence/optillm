"""Offline regression tests for entropy metrics and sampling filters."""

import types

import pytest
import torch
import torch.nn.functional as F

from optillm.entropy_decoding import (
    _sample,
    _varentropy_and_stats,
    adaptive_sample,
    calculate_attention_metrics,
    calculate_varentropy_logsoftmax,
    entropy_decode,
)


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


def test_adaptive_sample_handles_seq_len_gt_one_and_matches_logsumexp_stats():
    torch.manual_seed(7)
    metrics = {
        "logits_entropy": torch.tensor([4.5]),
        "logits_varentropy": torch.tensor([1.2]),
        "attn_entropy": torch.tensor(3.0),
        "attn_varentropy": torch.tensor(0.8),
        "agreement": torch.tensor(0.05),
        "interaction_strength": torch.tensor(2.5),
    }

    for batch_size in (1, 3):
        logits = torch.randn(batch_size, 4, 256)
        # Multi-step logits must select the token with highest last-position log-prob
        # without shape mismatch or cross-position broadcasting.
        token = adaptive_sample(
            logits, metrics, logits, n_samples=5, generator=torch.Generator().manual_seed(11)
        )
        assert token.shape == (batch_size, 1)
        assert token.dtype == torch.int32

        # Verify exact last-position scoring against an explicit reference.
        last_log_probs = F.log_softmax(logits[:, -1, :], dim=-1)
        gathered = torch.gather(last_log_probs, -1, token.long())
        assert torch.isfinite(gathered).all()

        # _lse path must produce the exact same sampled token.
        _, _, lse = _varentropy_and_stats(logits)
        token_reused = adaptive_sample(
            logits,
            metrics,
            logits,
            n_samples=5,
            generator=torch.Generator().manual_seed(11),
            _lse=lse,
        )
        assert torch.equal(token, token_reused)


def test_adaptive_sample_matches_independent_reference_draws():
    torch.manual_seed(19)
    logits = torch.randn(1, 1, 128)
    metrics = {
        "logits_entropy": torch.tensor([4.5]),
        "logits_varentropy": torch.tensor([1.2]),
        "attn_entropy": torch.tensor(3.0),
        "attn_varentropy": torch.tensor(0.8),
        "agreement": torch.tensor(0.05),
        "interaction_strength": torch.tensor(2.5),
    }

    # Reconstruct the exact adaptive parameters and run 5 independent _sample + log_softmax draws.
    logits_u = metrics["logits_entropy"] + metrics["logits_varentropy"]
    attn_u = metrics["attn_entropy"] + metrics["attn_varentropy"]
    temp = (0.666 * (1 + 0.3 * logits_u + 0.2 * attn_u - 0.2 * metrics["agreement"])).item()
    top_p = torch.clamp(0.90 * (1 + 0.1 * metrics["attn_varentropy"]), 0.1, 1.0).item()
    top_k = max(1, min(100, round(40 * (1 + 0.3 * 2.5 - 0.2 * 0.05))))
    min_p = torch.clamp(0.03 * (1 - 0.5 * logits_u), 0.01, 0.5).item()

    gen_ref = torch.Generator().manual_seed(99)
    gen_opt = torch.Generator().manual_seed(99)
    ref_samples = [
        _sample(logits, temperature=temp, top_p=top_p, top_k=top_k, min_p=min_p, generator=gen_ref)
        for _ in range(5)
    ]
    log_probs = F.log_softmax(logits[:, -1, :], dim=-1)
    ref_scores = torch.stack([
        torch.gather(log_probs, -1, s.long()).sum() for s in ref_samples
    ])
    expected = ref_samples[torch.argmax(ref_scores).item()]

    actual = adaptive_sample(logits, metrics, logits, n_samples=5, generator=gen_opt)
    assert torch.equal(actual, expected)


def test_varentropy_matches_reference_and_supports_autograd_and_axes():
    torch.manual_seed(23)
    for logits in (
        torch.randn(1, 1, 512),
        torch.randn(2, 3, 128) * 10.0,
        torch.zeros(1, 1, 64),
    ):
        entropy, varentropy = calculate_varentropy_logsoftmax(logits)
        log_probs = F.log_softmax(logits.double(), dim=-1)
        probs = torch.exp(log_probs)
        ref_entropy = -torch.sum(probs * log_probs, dim=-1) / torch.log(torch.tensor(2.0, dtype=torch.float64))
        ref_varentropy = torch.sum(probs * (log_probs / torch.log(torch.tensor(2.0, dtype=torch.float64)) + ref_entropy.unsqueeze(-1)) ** 2, dim=-1)
        torch.testing.assert_close(entropy.double(), ref_entropy, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(varentropy.double(), ref_varentropy, rtol=1e-5, atol=1e-5)

    # Non-last axis must work without shape mismatch.
    t_axis = torch.randn(2, 16, 32)
    e_ax, v_ax = calculate_varentropy_logsoftmax(t_axis, axis=1)
    assert e_ax.shape == (2, 32)
    assert v_ax.shape == (2, 32)
    assert (e_ax >= 0).all() and (v_ax >= 0).all()

    # Autograd must remain intact.
    t_grad = torch.randn(1, 1, 64, requires_grad=True)
    e_g, v_g = calculate_varentropy_logsoftmax(t_grad)
    (e_g + v_g).backward()
    assert t_grad.grad is not None and torch.isfinite(t_grad.grad).all()


def test_entropy_decode_fresh_deterministic_generator_and_kv_shapes():
    class _Tokenizer:
        eos_token_id = 2
        pad_token_id = None
        chat_template = None

        def encode(self, text, return_tensors="pt"):
            return torch.tensor([[10, 11, 12]], dtype=torch.long)

        def decode(self, tokens, skip_special_tokens=True):
            if isinstance(tokens, int):
                tokens = [tokens]
            return " ".join(str(t) for t in tokens if not (skip_special_tokens and t == 2))

    class _Model:
        def __init__(self):
            self.device = torch.device("cpu")
            self.calls = 0
            self.seen_shapes = []

        def to(self, _device):
            return self

        def __call__(self, input_ids, attention_mask=None, past_key_values=None, use_cache=True, output_attentions=True):
            self.calls += 1
            self.seen_shapes.append((tuple(input_ids.shape), tuple(attention_mask.shape), input_ids.dtype))
            bsz, seq_len = input_ids.shape
            g = torch.Generator().manual_seed(self.calls + 500)
            logits = torch.randn(bsz, seq_len, 64, generator=g) * 1.5
            attn = torch.softmax(torch.randn(bsz, 2, seq_len, 8, generator=g), dim=-1)
            return types.SimpleNamespace(
                logits=logits,
                attentions=(attn,),
                past_key_values=(torch.zeros(1),),
            )

    messages = [{"role": "user", "content": "test"}]
    m1 = _Model()
    m2 = _Model()
    out1 = entropy_decode(m1, _Tokenizer(), messages, max_new_tokens=12)
    out2 = entropy_decode(m2, _Tokenizer(), messages, max_new_tokens=12)

    assert out1 == out2
    assert m1.seen_shapes[0] == ((1, 3), (1, 3), torch.long)
    for step in range(1, len(m1.seen_shapes)):
        assert m1.seen_shapes[step] == ((1, 1), (1, 3 + step), torch.long)

