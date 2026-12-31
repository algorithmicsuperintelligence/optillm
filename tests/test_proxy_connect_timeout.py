"""
Guard tests for the documented timeouts.connect setting.

The proxy README documents ``timeouts.connect`` as "Maximum seconds for
initial connection" and ``ProxyClient`` loads it into ``connect_timeout``,
but requests to providers only received ``timeouts.request`` as their
timeout, so the connect phase was never bounded by the configured value.
These tests pin that the configured connect timeout reaches the provider
request, with the request timeout still bounding the remaining phases.
"""
from types import SimpleNamespace

import httpx

from optillm.plugins.proxy.client import ProxyClient


class _FakeCompletions:
    """Records the kwargs of every create() call and returns a stub response."""

    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        # The proxy only returns this object; it never inspects the body here.
        return SimpleNamespace(choices=[], usage=None)


class _FakeChat:
    def __init__(self):
        self.completions = _FakeCompletions()


class _FakeClient:
    def __init__(self):
        self.chat = _FakeChat()


def _make_client(timeouts):
    config = {
        'providers': [
            {
                'name': 'test_provider',
                'base_url': 'http://localhost:8000/v1',
                'api_key': 'test-key',
            }
        ],
        'routing': {'strategy': 'round_robin', 'health_check': {'enabled': False}},
        'timeouts': timeouts,
        'queue': {'max_concurrent': 10, 'timeout': 5},
    }
    client = ProxyClient(config)
    provider = client.active_providers[0]
    provider._client = _FakeClient()
    return client, provider


def _request_timeout_of(provider):
    """The timeout kwarg of the actual provider request (not the support probe)."""
    timed_calls = [c for c in provider._client.chat.completions.calls if 'timeout' in c]
    assert timed_calls, "provider request did not pass a timeout"
    return timed_calls[-1]['timeout']


def test_connect_timeout_bounds_provider_request_connect_phase():
    """timeouts.connect must bound the connect phase of provider requests."""
    client, provider = _make_client({'request': 30, 'connect': 7})

    client.chat.completions.create(
        model='gpt-4', messages=[{'role': 'user', 'content': 'hi'}]
    )

    timeout = _request_timeout_of(provider)
    assert isinstance(timeout, httpx.Timeout), (
        f"expected a phase-aware httpx.Timeout, got {timeout!r}"
    )
    assert timeout.connect == 7, (
        f"configured timeouts.connect (7) should bound the connect phase, "
        f"got {timeout.connect}"
    )
    assert timeout.read == 30, (
        f"timeouts.request (30) should still bound the read phase, "
        f"got {timeout.read}"
    )


def test_connect_timeout_default_matches_documented_default():
    """Without a timeouts section the connect phase uses the documented 5s."""
    client, provider = _make_client({})

    client.chat.completions.create(
        model='gpt-4', messages=[{'role': 'user', 'content': 'hi'}]
    )

    timeout = _request_timeout_of(provider)
    assert isinstance(timeout, httpx.Timeout), (
        f"expected a phase-aware httpx.Timeout, got {timeout!r}"
    )
    assert timeout.connect == 5, (
        f"default timeouts.connect (5, per the docs) should bound the connect "
        f"phase, got {timeout.connect}"
    )
    assert timeout.read == 30, (
        f"default timeouts.request (30) should bound the read phase, "
        f"got {timeout.read}"
    )


if __name__ == '__main__':
    test_connect_timeout_bounds_provider_request_connect_phase()
    test_connect_timeout_default_matches_documented_default()
    print("✅ Proxy connect timeout wiring tests passed")
