"""Regression and equivalence tests for DeepConf confidence and trace generation."""

import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from optillm.deepconf.confidence import ConfidenceCalculator
from optillm.deepconf.processor import DeepConfProcessor


@pytest.mark.parametrize("vocab_size", [1, 5, 64, 32000, 65536])
def test_confidence_and_entropy_match_log_softmax_reference(vocab_size):
    torch.manual_seed(17)
    calc = ConfidenceCalculator(window_size=8, top_k=5)
    cases = [
        torch.randn(vocab_size),
        torch.zeros(vocab_size),
        torch.randn(vocab_size) * 12.0,
    ]
    if vocab_size >= 6:
        clustered = torch.zeros(vocab_size)
        clustered[:6] = torch.tensor([25.0, 24.5, 24.0, 23.5, 23.0, 22.5])
        cases.append(clustered)

    for logits in cases:
        ref_log_probs = F.log_softmax(logits.double(), dim=-1)
        ref_probs = ref_log_probs.exp()
        ref_entropy = float(-(ref_probs * ref_log_probs).sum().item())
        assert calc.calculate_token_entropy(logits) == pytest.approx(ref_entropy, rel=1e-4, abs=1e-5)

        for k in (1, 3, 5, 10):
            k_eff = min(k, vocab_size)
            ref_conf = float(-torch.topk(ref_log_probs, k=k_eff).values.mean().item())
            assert calc.calculate_token_confidence(logits, k=k) == pytest.approx(
                ref_conf, rel=1e-4, abs=1e-5
            )


def test_confidence_supports_non_contiguous_multidim_fp16_and_grad():
    torch.manual_seed(29)
    calc = ConfidenceCalculator(top_k=5)

    # Non-contiguous 1D slice
    base = torch.randn(2000)
    sliced = base[::2]
    ref = float(-torch.topk(F.log_softmax(sliced, dim=-1), k=5).values.mean().item())
    assert calc.calculate_token_confidence(sliced) == pytest.approx(ref, rel=1e-4, abs=1e-5)

    # 2D and 3D tensors
    for shape in ((3, 256), (2, 4, 256)):
        t = torch.randn(*shape)
        ref_e = float(-(F.softmax(t.double(), dim=-1) * F.log_softmax(t.double(), dim=-1)).sum().item())
        ref_c = float(-torch.topk(F.log_softmax(t.double(), dim=-1), k=5).values.mean().item())
        assert calc.calculate_token_entropy(t) == pytest.approx(ref_e, rel=1e-4, abs=1e-5)
        assert calc.calculate_token_confidence(t) == pytest.approx(ref_c, rel=1e-4, abs=1e-5)

    # float16
    t16 = torch.randn(128, dtype=torch.float16)
    assert isinstance(calc.calculate_token_confidence(t16), float)
    assert isinstance(calc.calculate_token_entropy(t16), float)

    # Autograd-enabled tensor must not fail with in-place modification errors
    t_grad = torch.randn(128, requires_grad=True)
    assert calc.calculate_token_entropy(t_grad) > 0
    assert calc.calculate_token_confidence(t_grad) > 0
    F.log_softmax(t_grad, dim=-1).sum().backward()
    assert t_grad.grad is not None and torch.isfinite(t_grad.grad).all()


def test_sliding_window_o1_running_sum_matches_exact_mean():
    calc = ConfidenceCalculator(window_size=32, top_k=3)
    rng = np.random.default_rng(99)
    values = rng.uniform(0.2, 12.0, size=500).tolist()

    for v in values:
        calc.token_confidences.append(v)
        if len(calc.token_confidences) >= calc.window_size:
            calc._update_group_confidence()

    assert len(calc.group_confidences) == len(values) - calc.window_size + 1
    for idx, group_conf in enumerate(calc.group_confidences):
        expected = float(np.mean(values[idx : idx + calc.window_size]))
        assert group_conf == pytest.approx(expected, rel=1e-12, abs=1e-12)

    assert calc.get_average_trace_confidence() == pytest.approx(float(np.mean(values)), rel=1e-12)
    num_bottom = max(1, len(calc.group_confidences) // 10)
    expected_bottom = float(np.mean(sorted(calc.group_confidences)[:num_bottom]))
    assert calc.get_bottom_10_percent_confidence() == pytest.approx(expected_bottom, rel=1e-12)


def test_generate_single_trace_decodes_once_and_preserves_utf8():
    decode_calls = []

    class _ByteBPETokenizer:
        eos_token_id = 2

        def apply_chat_template(self, messages, return_tensors="pt", add_generation_prompt=True):
            return types.SimpleNamespace(input_ids=torch.tensor([[10, 11]], dtype=torch.long))

        def decode(self, token_ids):
            decode_calls.append(list(token_ids))
            # Token IDs 100, 101, 102 form the 3-byte UTF-8 character "∑" (U+2211: E2 88 91).
            mapping = {100: b"\xe2", 101: b"\x88", 102: b"\x91", 103: b" = 10"}
            raw = b"".join(mapping[t] for t in token_ids)
            return raw.decode("utf-8")

    class _DeterministicModel:
        device = torch.device("cpu")

        def __init__(self):
            self.step = 0
            self.seq = [100, 101, 102, 103, 2]

        def __call__(self, input_ids, past_key_values=None, use_cache=True):
            logits = torch.full((1, 1, 128), -20.0)
            logits[0, 0, self.seq[self.step]] = 20.0
            self.step += 1
            return types.SimpleNamespace(logits=logits, past_key_values=past_key_values)

    processor = DeepConfProcessor(
        _DeterministicModel(),
        _ByteBPETokenizer(),
        {"max_tokens_per_trace": 10, "temperature": 0.7, "window_size": 2, "top_k": 5},
    )
    trace = processor.generate_single_trace([{"role": "user", "content": "sum"}])

    assert trace.tokens == [100, 101, 102, 103]
    assert trace.text == "∑ = 10"
    # Must decode once at end of trace, not once per token.
    assert decode_calls == [[100, 101, 102, 103]]


def test_generate_single_trace_zero_temperature_and_warmup_zero():
    class _Tokenizer:
        eos_token_id = 2

        def apply_chat_template(self, messages, return_tensors="pt", add_generation_prompt=True):
            return torch.tensor([[5, 6]], dtype=torch.long)

        def decode(self, token_ids):
            return "".join(str(t) for t in token_ids)

    class _Model:
        device = torch.device("cpu")

        def __init__(self):
            self.step = 0

        def __call__(self, input_ids, past_key_values=None, use_cache=True):
            logits = torch.zeros((1, 1, 16))
            if self.step < 3:
                logits[0, 0, 7 + self.step] = 10.0
            else:
                logits[0, 0, 2] = 10.0
            self.step += 1
            return types.SimpleNamespace(logits=logits, past_key_values=past_key_values)

    processor = DeepConfProcessor(
        _Model(),
        _Tokenizer(),
        {"warmup_samples": 0, "max_traces": 1, "max_tokens_per_trace": 6, "temperature": 0.0},
    )
    trace = processor.generate_single_trace([{"role": "user", "content": "q"}])
    assert trace.tokens == [7, 8, 9]
    assert trace.text == "789"

    # process_online with warmup_samples=0 must not fail with TypeError comparing against None.
    processor_fresh = DeepConfProcessor(
        _Model(),
        _Tokenizer(),
        {"warmup_samples": 0, "max_traces": 1, "max_tokens_per_trace": 6, "temperature": 0.0},
    )
    answer, stats = processor_fresh.process_online([{"role": "user", "content": "q"}])
    assert answer == "789"
    assert stats["total_traces"] == 1
