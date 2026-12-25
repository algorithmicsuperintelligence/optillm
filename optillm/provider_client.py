"""
Per-request wrapper around the provider client.

An approach can make many provider calls for one request, often in parallel.
Wrapping the client in one place lets the server report the prompt tokens those
calls really used, and cap how many run at once so that a burst does not hit the
provider's rate limit.
"""
import threading
from typing import Any, Optional

_limiter: Optional[threading.Semaphore] = None


def set_max_concurrent_calls(limit: int) -> None:
    """Cap provider calls in flight across all requests. 0 means no limit."""
    global _limiter
    _limiter = threading.BoundedSemaphore(limit) if limit and limit > 0 else None


def response_text(response: Any, source: str) -> str:
    """Return the text of the first choice, or raise a clear error if there is none.

    Providers can answer with no choices or no content when they throttle,
    filter or fail a request.
    """
    choices = getattr(response, 'choices', None)
    content = choices[0].message.content if choices else None
    if content is None:
        raise ValueError(f"{source}: the provider returned an empty response")
    return content


class ProviderClient:
    """Behaves like the wrapped client while counting usage and limiting concurrency."""

    def __init__(self, provider: Any):
        self._provider = provider
        self._lock = threading.Lock()
        self.prompt_tokens = 0
        self.chat = _Chat(self)

    def __getattr__(self, name):
        return getattr(self._provider, name)

    @property
    def __class__(self):
        # Some plugins choose their settings from the client's class
        return type(self._provider)

    def _create(self, *args, **kwargs):
        limiter = _limiter
        if limiter is None:
            response = self._provider.chat.completions.create(*args, **kwargs)
        else:
            with limiter:
                response = self._provider.chat.completions.create(*args, **kwargs)

        usage = response.get('usage') if isinstance(response, dict) else getattr(response, 'usage', None)
        tokens = usage.get('prompt_tokens') if isinstance(usage, dict) else getattr(usage, 'prompt_tokens', None)
        if isinstance(tokens, int):
            with self._lock:
                self.prompt_tokens += tokens
        return response


class _Chat:
    def __init__(self, client: ProviderClient):
        self.completions = _Completions(client)


class _Completions:
    def __init__(self, client: ProviderClient):
        self._client = client

    def create(self, *args, **kwargs):
        return self._client._create(*args, **kwargs)
