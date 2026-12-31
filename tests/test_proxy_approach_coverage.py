#!/usr/bin/env python3
"""
Coverage guard for the proxy plugin's approach routing.

The proxy plugin advertises compatibility with any OptiLLM approach or plugin
(optillm/plugins/proxy/README.md) and wraps approaches per request via
proxy_wrap. ApproachHandler routes those requests through a hardcoded map of
built-in approaches. If an approach exists in server.known_approaches but not
in that map, proxy_wrap requests for it silently fall back to a plain provider
call instead of running the approach.

These tests keep the map and known_approaches in sync and prove routing works
end to end for the approach that was missing (mars).
"""

import os
import sys
import threading
from types import SimpleNamespace

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optillm import server
from optillm.plugins.proxy.approach_handler import ApproachHandler

QUESTION = 'What is 2 + 2?'
# Satisfies the parsers of approaches that expect a boxed answer, like the
# regression matrix's stub reply.
REPLY = 'Rating: 8\n<thinking>Adding.</thinking>\n<output>The answer is \\boxed{4}</output>'


class StubProvider:
    """Minimal OpenAI-shaped stub; the regression matrix uses the same shape."""

    def __init__(self, reply=REPLY):
        self.reply = reply
        self.calls = []
        self.lock = threading.Lock()
        self.chat = self.completions = self

    def create(self, **kwargs):
        with self.lock:
            self.calls.append(kwargs)
        content = self.reply(kwargs) if callable(self.reply) else self.reply
        body = {
            'id': 'x', 'object': 'chat.completion', 'created': 1, 'model': kwargs['model'],
            'choices': [{'index': 0, 'finish_reason': 'stop',
                         'message': {'role': 'assistant', 'content': content}}],
            'usage': {'prompt_tokens': 5, 'completion_tokens': 3, 'total_tokens': 8},
        }
        return _Response(body)


class _Response:
    """Attribute access like the OpenAI SDK's response, plus model_dump()."""

    def __init__(self, body):
        self._body = body
        self.id, self.model = body['id'], body['model']
        self.usage = SimpleNamespace(**body['usage'], completion_tokens_details=None)
        self.choices = [SimpleNamespace(index=c['index'], finish_reason=c['finish_reason'],
                                        message=SimpleNamespace(tool_calls=None, **c['message']))
                        for c in body['choices']]

    def model_dump(self):
        return self._body


def test_proxy_handler_covers_every_known_approach():
    """known_approaches must stay routable through the proxy plugin.

    'none' is the pass-through and has no handler on purpose: the proxy plugin
    routes it as a direct provider call.
    """
    handler = ApproachHandler()
    handler._discover_approaches()
    expected = set(server.known_approaches) - {'none'}
    missing = expected - set(handler._approaches_cache)
    assert not missing, (
        f'approaches not routable via proxy_wrap: {sorted(missing)}; '
        'add them to ApproachHandler._discover_approaches()')


def test_proxy_handler_routes_mars_end_to_end():
    """mars must actually run when wrapped through the proxy, not fall back."""
    provider = StubProvider()
    handler = ApproachHandler()
    # max_tokens <= 4000 selects MARS's lightweight config: two agents, two
    # iterations, no aggregation or strategy network.
    result = handler.handle('mars', 'You are helpful.', QUESTION, provider, 'test-model',
                            request_config={'max_tokens': 3000})
    assert result is not None, 'proxy_wrap fell back: mars is not routed'
    text, tokens = result
    assert isinstance(text, str) and text
    assert isinstance(tokens, int)
    assert provider.calls, 'mars made no provider calls'
