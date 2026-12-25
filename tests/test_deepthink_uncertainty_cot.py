"""
Tests for UncertaintyRoutedCoT token-limit forwarding.

The constructor reads max_completion_tokens (preferred) or max_tokens
(deprecated) from request_config. The limit must be sent to the API under
the keyword it originated from, because o-series and gpt-5 models reject
max_tokens. These tests use a stub client that records the kwargs of every
chat.completions.create call; no API key or network access is needed.
"""

import unittest
from types import SimpleNamespace

from optillm.plugins.deepthink.uncertainty_cot import UncertaintyRoutedCoT


def _make_response(content="The answer is 42."):
    """Build a minimal chat.completions response object."""
    message = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    return SimpleNamespace(choices=[choice], usage=SimpleNamespace(completion_tokens=10))


class RecordingClient:
    """Stub OpenAI-like client that records create() kwargs."""

    def __init__(self):
        self.calls = []
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return _make_response()


class TestTokenLimitForwarding(unittest.TestCase):

    def _run(self, request_config=None, num_samples=2):
        client = RecordingClient()
        cot = UncertaintyRoutedCoT(client, "test-model", request_config=request_config)
        result = cot.generate_with_uncertainty_routing("Solve: 6 * 7", num_samples=num_samples)
        return client, result

    def test_max_completion_tokens_forwarded(self):
        """When the limit comes from max_completion_tokens, every create call
        (samples and greedy) must use that keyword and never max_tokens."""
        client, result = self._run({"max_completion_tokens": 512})
        # num_samples sampled calls plus one greedy call
        self.assertEqual(len(client.calls), 3)
        for call in client.calls:
            self.assertEqual(call.get("max_completion_tokens"), 512)
            self.assertNotIn("max_tokens", call)
        self.assertIn("final_response", result)

    def test_max_tokens_forwarded(self):
        """When only max_tokens is configured, the legacy keyword is kept and
        no max_completion_tokens keyword is added."""
        client, _ = self._run({"max_tokens": 256})
        self.assertEqual(len(client.calls), 3)
        for call in client.calls:
            self.assertEqual(call.get("max_tokens"), 256)
            self.assertNotIn("max_completion_tokens", call)

    def test_default_limit_uses_max_tokens(self):
        """With no request_config, the default limit is sent as max_tokens."""
        client, _ = self._run(None, num_samples=1)
        self.assertEqual(len(client.calls), 2)
        for call in client.calls:
            self.assertEqual(call.get("max_tokens"), 16382)
            self.assertNotIn("max_completion_tokens", call)

    def test_max_completion_tokens_preferred_when_both_present(self):
        """max_completion_tokens wins over max_tokens when both are set."""
        client, _ = self._run({"max_completion_tokens": 512, "max_tokens": 256})
        self.assertEqual(len(client.calls), 3)
        for call in client.calls:
            self.assertEqual(call.get("max_completion_tokens"), 512)
            self.assertNotIn("max_tokens", call)

    def test_other_generation_kwargs_preserved(self):
        """The sampled calls keep temperature/top_p and the greedy call uses
        temperature 0.0, independent of the token-limit keyword."""
        client, _ = self._run({"max_completion_tokens": 512}, num_samples=2)
        sampled_calls = client.calls[:2]
        for call in sampled_calls:
            self.assertEqual(call["temperature"], 0.7)
            self.assertEqual(call["top_p"], 0.95)
            self.assertEqual(call["model"], "test-model")
        greedy_call = client.calls[2]
        self.assertEqual(greedy_call["temperature"], 0.0)
        self.assertNotIn("top_p", greedy_call)


if __name__ == "__main__":
    unittest.main()
