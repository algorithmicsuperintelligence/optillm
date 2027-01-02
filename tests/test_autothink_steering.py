"""Regression, equivalence, and autograd tests for AutoThink steering vectors and hooks."""

import pytest
import torch

from optillm.autothink.steering import (
    SteeringHook,
    SteeringVectorManager,
    install_steering_hooks,
    remove_steering_hooks,
)


def _make_vector(idx: int, hidden_dim: int = 64) -> dict:
    return {
        "pivot_context": "context prefix " * 10 + f"unique_tail_{idx}",
        "pivot_token": f"tok_{idx}",
        "reasoning_pattern": "exploration" if idx % 2 == 0 else "numerical_accuracy",
        "steering_vector": [float((idx + j) % 11 - 5) * 0.1 for j in range(hidden_dim)],
        "prob_delta": 0.5,
        "is_positive": (idx % 3 != 0),
    }


def test_manager_o1_lookup_preserves_first_match_and_dynamic_updates():
    mgr = SteeringVectorManager(dataset_name="", target_layer=5, device="cpu")
    v0 = _make_vector(0)
    v1 = dict(_make_vector(1), pivot_context=v0["pivot_context"])  # duplicate key
    v2 = _make_vector(2)
    mgr.steering_vectors = [v0, v1, v2]

    # First-match semantics preserved for duplicate keys
    assert mgr.get_steering_vector("q", v0["pivot_context"][-100:]) is v0
    assert mgr.get_steering_vector("q", v2["pivot_context"][-100:]) is v2
    assert mgr.get_steering_vector("q", "nonexistent_key") is None
    assert mgr.get_steering_vector("q", None) is None

    # Appending a new vector updates index automatically
    v3 = _make_vector(3)
    mgr.steering_vectors.append(v3)
    assert mgr.get_steering_vector("q", v3["pivot_context"][-100:]) is v3


def test_hook_apply_steering_matches_reference_preserves_autograd_and_non_mutation():
    torch.manual_seed(11)
    mgr = SteeringVectorManager(dataset_name="", target_layer=0, device="cpu")
    vec_pos = _make_vector(1, hidden_dim=64)
    vec_neg = _make_vector(3, hidden_dim=64)
    hook = SteeringHook(mgr, layer_num=0)

    for shape in ((1, 1, 64), (1, 16, 64), (3, 8, 64), (2, 1, 3, 64)):
        hs = torch.randn(*shape)
        hs_orig = hs.clone()
        for vec in (vec_pos, vec_neg):
            out = hook._apply_steering_vector(hs, vec, scaling_factor=2.0)
            # Input must never be mutated
            torch.testing.assert_close(hs, hs_orig, rtol=0, atol=0)
            # Output matches exact normalized formula
            v_t = torch.tensor(vec["steering_vector"], dtype=hs.dtype)
            v_n = torch.nn.functional.normalize(v_t, dim=0)
            scale = min(max(2.0 * 0.5, 0.0), 3.0)
            if not vec["is_positive"]:
                scale = -scale
            expected = hs_orig.clone()
            expected[-1, -1, :] = expected[-1, -1, :] + scale * v_n
            torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)

    # Autograd must NOT be broken by .detach()
    hs_grad = torch.randn(2, 4, 64, requires_grad=True)
    out_grad = hook._apply_steering_vector(hs_grad, vec_pos, scaling_factor=1.5)
    assert out_grad.requires_grad
    out_grad.sum().backward()
    assert hs_grad.grad is not None
    assert torch.isfinite(hs_grad.grad).all()
    # Earlier positions receive gradient of 1.0 (previously lost due to .detach())
    torch.testing.assert_close(hs_grad.grad[0, 0, :], torch.ones(64))

    # Tuple output from transformer layer is preserved
    hook.active_pattern = "numerical_accuracy"
    hook.current_vector = vec_pos
    hs_in = torch.randn(1, 1, 64)
    extra = torch.randn(1, 1, 64)
    res = hook(None, None, (hs_in, extra))
    assert isinstance(res, tuple) and len(res) == 2
    assert res[1] is extra
    assert res[0].shape == hs_in.shape
    hook.reset()
    assert hook._prepared_norm is None


def test_hook_apply_steering_reverts_on_nan_and_shape_mismatch():
    mgr = SteeringVectorManager(dataset_name="", target_layer=0, device="cpu")
    hook = SteeringHook(mgr, layer_num=0)
    vec_nan = dict(_make_vector(0, hidden_dim=16), steering_vector=[float("nan")] * 16)
    hs = torch.randn(1, 2, 16)
    out = hook._apply_steering_vector(hs, vec_nan, scaling_factor=1.0)
    assert out is hs

    vec_wrong_dim = _make_vector(0, hidden_dim=32)
    out2 = hook._apply_steering_vector(hs, vec_wrong_dim, scaling_factor=1.0)
    assert out2 is hs


def test_token_match_index_exact_partial_fuzzy_and_dynamic_mutation():
    mgr = SteeringVectorManager(dataset_name="", target_layer=0, device="cpu")
    v_a = dict(_make_vector(0), reasoning_pattern="organization")
    v_b = dict(_make_vector(1), reasoning_pattern="self_correction")
    mgr.tokenized_contexts = {
        (10, 11, 12, 13, 14, 15, 16, 17, 18, 19): v_a,
        (30, 31, 32, 33, 34, 35, 36, 37, 38, 39): v_b,
    }

    hook = SteeringHook(mgr, layer_num=0)

    # Partial match on second half of context (5 tokens >= 10 // 2)
    hook.token_history = [999, 35, 36, 37, 38, 39]
    assert hook._try_token_match() is True
    assert hook.current_vector is v_b

    # Full match on context
    hook.reset()
    hook.token_history = [0, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    assert hook._try_token_match() is True
    assert hook.current_vector is v_a

    # Fuzzy match (>= 70% overlap) still works without duplicate execution
    hook.reset()
    hook.token_history = [10, 11, 12, 13, 14, 15, 16, 17, 999, 999]
    assert hook._try_token_match() is True
    assert hook.current_vector is v_a

    # Mutating manager.tokenized_contexts rebuilds index cleanly
    v_c = dict(_make_vector(2), reasoning_pattern="exploration")
    mgr.tokenized_contexts[(70, 71, 72, 73, 74, 75)] = v_c
    hook.reset()
    hook.token_history = [1, 70, 71, 72, 73, 74, 75]
    assert hook._try_token_match() is True
    assert hook.current_vector is v_c


def test_install_and_remove_steering_hooks():
    class _DummyLayer(torch.nn.Module):
        def forward(self, x):
            return (x * 2.0, x)

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_DummyLayer()])

    mgr = SteeringVectorManager(dataset_name="", target_layer=0, device="cpu")
    model = _DummyModel()
    hooks = install_steering_hooks(model, mgr)
    assert len(hooks) == 1
    hook, _ = hooks[0]
    vec = _make_vector(1, hidden_dim=32)
    hook.current_vector = vec
    hook.active_pattern = "numerical_accuracy"

    x = torch.ones(1, 1, 32)
    out, _ = model.layers[0](x)
    assert not torch.allclose(out, x * 2.0)
    remove_steering_hooks(hooks)
    out_after, _ = model.layers[0](x)
    torch.testing.assert_close(out_after, x * 2.0)
