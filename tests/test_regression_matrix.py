#!/usr/bin/env python3
"""
Regression matrix: every approach and plugin, through the real HTTP endpoints.

Approaches and plugins are discovered, not listed, so a new one is covered as
soon as it exists. If a new plugin cannot run offline, add it to NOT_OFFLINE
with the reason and give it its own test file.

The provider is a stub, so these tests check the contract (status, response
shape, usage, errors, isolation between requests), not answer quality.
"""

import ast
import glob
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import DEFAULT, patch

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

import optillm
from optillm import plugin_approaches, server
from optillm.code_execution import CODE_EXECUTION_SLUGS

CHAT, LEGACY, MESSAGES = '/v1/chat/completions', '/v1/completions', '/v1/messages'
QUESTION = 'What is 2 + 2?'
# Satisfies the parsers of approaches that expect ratings, tags or a boxed answer
REPLY = 'Rating: 8\n<thinking>Adding.</thinking>\n<output>The answer is \\boxed{4}</output>'
# Error text that means an approach crashed on a bad response instead of handling it
RAW_ERRORS = re.compile(r"list index out of range|NoneType|not subscriptable|has no attribute|referenced before|"
                        r"not associated with a value|unexpected keyword|positional argument|expected string or bytes")

NOT_OFFLINE = {
    'deep_research': 'searches the web',
    'json': 'loads a local model',
    'longcepo': 'downloads a tokenizer',
    'mcp': 'starts MCP servers',
    'privacy': 'downloads a spaCy model',
    'proxy': 'reads the user\'s provider config; see test_proxy_plugin.py',
    'router': 'downloads a classifier',
    'spl': 'writes to its strategy database; see test_plugins.py',
    'web_search': 'starts Chrome',
}


def plugin_slugs():
    slugs = {}
    for path in sorted(glob.glob(os.path.join(ROOT, 'optillm', 'plugins', '*.py'))):
        for node in ast.parse(open(path, encoding='utf-8').read()).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', None) == 'SLUG':
                slugs[node.value.value] = path
    return slugs


PLUGINS = plugin_slugs()
# Code-executing approaches are off by default; see test_request_restrictions.py
OFFLINE = [slug for slug in [*server.known_approaches, *PLUGINS]
           if slug not in NOT_OFFLINE and slug not in CODE_EXECUTION_SLUGS]
# 'none' forwards the provider's response as it is, so there is nothing to handle
OPTIMIZING = [slug for slug in OFFLINE if slug != 'none']


class StubProvider:
    """Thread-safe provider. `reply` is a string, None (no content), [] (no choices) or an exception."""

    def __init__(self, reply=REPLY, finish_reason='stop'):
        self.reply = reply
        self.finish_reason = finish_reason
        self.calls = []
        self.lock = threading.Lock()
        self.chat = self.completions = self
        self.models = SimpleNamespace(list=lambda: [], retrieve=lambda model: SimpleNamespace())

    def create(self, **kwargs):
        with self.lock:
            self.calls.append(kwargs)
        if isinstance(self.reply, Exception):
            raise self.reply
        content = self.reply(kwargs) if callable(self.reply) else self.reply
        choices = [] if content == [] else [
            {'index': i, 'finish_reason': self.finish_reason, 'message': {'role': 'assistant', 'content': content}}
            for i in range(kwargs.get('n') or 1)]
        body = {'id': 'x', 'object': 'chat.completion', 'created': 1, 'model': kwargs['model'], 'choices': choices,
                'usage': {'prompt_tokens': 5, 'completion_tokens': 3, 'total_tokens': 8}}
        return _Response(body)


class _Response:
    """Attribute access like the OpenAI SDK's response, plus model_dump()."""

    def __init__(self, body):
        self._body = body
        self.id, self.model = body['id'], body['model']
        self.usage = SimpleNamespace(**body['usage'], completion_tokens_details=None)
        self.choices = [SimpleNamespace(index=c['index'], finish_reason=c['finish_reason'], logprobs=None,
                                        message=SimpleNamespace(tool_calls=None, **c['message']))
                        for c in body['choices']]

    def model_dump(self):
        return self._body


@pytest.fixture(scope='module', autouse=True)
def server_setup():
    """What main() does before serving, without starting the server."""
    server.load_plugins()
    with patch.object(sys, 'argv', ['optillm']):
        defaults = vars(server.parse_args())
    with patch.object(server, 'cepo_config', server.init_cepo_config(defaults), create=True):
        yield


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.delenv('OPTILLM_ENABLE_UNSAFE_PLUGINS', raising=False)
    for key, value in {'approach': 'auto', 'optillm_api_key': '', 'base_url': '', 'enable_unsafe_plugins': ''}.items():
        monkeypatch.setitem(server.server_config, key, value)


def post(provider, slug, path=CHAT, content=QUESTION, **body):
    body = {'model': f'{slug}-test-model', 'max_tokens': 256, **body}
    if path == LEGACY:
        body['prompt'] = content
    else:
        body.setdefault('messages', [{'role': 'user', 'content': content}])
    with patch.object(server, 'get_config', return_value=(provider, 'key')):
        return server.app.test_client().post(path, json=body)


# Discovery

def test_every_plugin_loads():
    missing = set(PLUGINS) - set(plugin_approaches) - CODE_EXECUTION_SLUGS
    assert not missing, f'plugins that failed to import: {sorted(missing)}'


def test_exclusions_are_current():
    assert set(NOT_OFFLINE) <= set(PLUGINS), 'NOT_OFFLINE names a plugin that no longer exists'


def test_plugin_names_do_not_shadow_approaches():
    assert not set(PLUGINS) & set(server.known_approaches)


@pytest.mark.parametrize('slug', sorted({*server.known_approaches, *PLUGINS} - {'none'}))
def test_every_approach_is_documented(slug):
    with open(os.path.join(ROOT, 'README.md'), encoding='utf-8') as readme:
        assert f'`{slug}`' in readme.read(), f'add {slug} to the tables in README.md'


# Contract

@pytest.mark.parametrize('slug', OFFLINE)
def test_chat_completion(slug):
    provider = StubProvider()
    response = post(provider, slug)
    body = response.get_json()
    assert response.status_code == 200, body
    message = body['choices'][0]['message']
    assert message['role'] == 'assistant'
    assert isinstance(message['content'], str) and message['content'].strip()
    usage = body['usage']
    assert usage['prompt_tokens'] > 0 and usage['completion_tokens'] >= 0
    assert usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens']
    # The prefix selects the approach and must never reach the provider
    assert {call['model'] for call in provider.calls} <= {'test-model'}


@pytest.mark.parametrize('slug', OPTIMIZING)
def test_streaming(slug):
    text = post(StubProvider(), slug, stream=True, stream_options={'include_usage': True}).get_data(as_text=True)
    data = [line[len('data: '):] for line in text.splitlines() if line.startswith('data: ')]
    assert data[-1] == '[DONE]'
    chunks = [json.loads(line) for line in data[:-1]]
    assert ''.join(c['choices'][0]['delta'].get('content') or '' for c in chunks if c['choices']).strip()
    assert chunks[-1]['choices'] == [] and chunks[-1]['usage']['total_tokens'] > 0


@pytest.mark.parametrize('slug', OPTIMIZING)
def test_other_endpoints(slug):
    legacy = post(StubProvider(), slug, LEGACY)
    assert legacy.status_code == 200 and legacy.get_json()['choices'][0]['text'].strip()
    message = post(StubProvider(), slug, MESSAGES)
    assert message.status_code == 200 and message.get_json()['content'][0]['text'].strip()


@pytest.mark.parametrize('slug', OPTIMIZING)
def test_multi_turn_conversation(slug):
    response = post(StubProvider(), slug, messages=[
        {'role': 'system', 'content': 'Be brief.'}, {'role': 'user', 'content': 'Hi'},
        {'role': 'assistant', 'content': 'Hello'},
        {'role': 'user', 'content': [{'type': 'text', 'text': QUESTION}]}])
    assert response.status_code == 200, response.get_json()


# Failure handling

@pytest.mark.parametrize('reply', [[], None, ''], ids=['no-choices', 'no-content', 'empty-text'])
@pytest.mark.parametrize('slug', OPTIMIZING)
def test_bad_provider_response(slug, reply):
    response = post(StubProvider(reply), slug)
    assert response.status_code in (200, 500)
    if response.status_code == 500:
        error = response.get_json()['error']
        assert error and not RAW_ERRORS.search(error), f'{slug} crashed on a bad response: {error}'


@pytest.mark.parametrize('slug', OPTIMIZING)
def test_truncated_provider_response(slug):
    response = post(StubProvider(finish_reason='length'), slug)
    assert response.status_code in (200, 500)
    if response.status_code == 500:
        assert not RAW_ERRORS.search(response.get_json()['error'])


@pytest.mark.parametrize('slug', OFFLINE)
def test_provider_failure_is_reported_as_json(slug):
    response = post(StubProvider(RuntimeError('provider is down')), slug)
    assert response.status_code in (200, 500)
    assert response.is_json
    if response.status_code == 500:
        assert not RAW_ERRORS.search(response.get_json()['error'])


# Combining approaches and isolation between requests

def test_pipeline_and_parallel():
    assert post(StubProvider(), 're2&cot_reflection').status_code == 200
    parallel = post(StubProvider(), 're2|leap').get_json()
    assert len(parallel['choices']) == 2


def test_n_returns_n_choices():
    assert len(post(StubProvider(), 're2', n=3).get_json()['choices']) == 3


@pytest.fixture
def batch_mode():
    """Install the real batch worker without starting a listening server."""
    args = ['optillm', '--batch-mode', '--batch-size', '1', '--batch-wait-ms', '10', '--optillm-api-key', '']
    with (
        patch.object(sys, 'argv', args), patch.object(server.app, 'run'),
        patch.dict(server.server_config), patch.object(optillm, 'conversation_logger'),
        patch.multiple(server, request_batcher=None, conversation_logger=None, cepo_config=None,
                       logging_levels={}, load_plugins=DEFAULT, set_max_concurrent_calls=DEFAULT),
    ):
        server.main()
        try:
            yield
        finally:
            server.request_batcher.shutdown()


def test_batched_passthrough_preserves_messages_and_choices(batch_mode):
    provider = StubProvider('Assistant: original answer', finish_reason='length')
    call = {'id': 'call_1', 'type': 'function', 'function': {'name': 'weather', 'arguments': '{}'}}
    messages = [
        {'role': 'user', 'content': 'Weather?'},
        {'role': 'assistant', 'content': None, 'tool_calls': [call]},
        {'role': 'tool', 'tool_call_id': 'call_1', 'content': 'Sunny'},
    ]
    response = post(provider, 'none', messages=messages, n=2)
    assert response.status_code == 200, response.get_json()
    assert [request['messages'] for request in provider.calls] == [messages]
    body = response.get_json()
    assert body['id'] == 'x'
    assert [choice['message']['content'] for choice in body['choices']] == ['Assistant: original answer'] * 2
    assert [choice['finish_reason'] for choice in body['choices']] == ['length', 'length']
    assert body['usage'] == {'prompt_tokens': 5, 'completion_tokens': 3, 'total_tokens': 8}


def test_batched_passthrough_legacy_completions(batch_mode):
    response = post(StubProvider('hello'), 'none', LEGACY)
    assert response.status_code == 200, response.get_json()
    assert response.get_json()['choices'][0]['text'] == 'hello'
    assert response.get_json()['usage']['total_tokens'] == 8


def test_batched_passthrough_messages(batch_mode):
    response = post(StubProvider('hello', finish_reason='length'), 'none', MESSAGES)
    assert response.status_code == 200, response.get_json()
    assert response.get_json()['stop_reason'] == 'max_tokens'
    assert response.get_json()['usage'] == {'input_tokens': 5, 'output_tokens': 3}


def test_requests_do_not_change_server_settings():
    before = json.dumps(server.server_config, sort_keys=True, default=str)
    for slug in OFFLINE:
        post(StubProvider(), slug, temperature=0.123, best_of_n=1, mcts_simulations=1, n=1)
    assert json.dumps(server.server_config, sort_keys=True, default=str) == before


@pytest.mark.parametrize('slug', OPTIMIZING)
def test_usage_counts_only_the_current_request(slug):
    """A second request must not report the completion tokens of the first one."""
    for _ in range(2):
        provider = StubProvider()
        usage = post(provider, slug).get_json()['usage']
        # StubProvider bills 3 completion tokens per call
        assert usage['completion_tokens'] <= 3 * len(provider.calls)


def test_concurrent_pvg_requests_report_their_own_usage():
    provider = StubProvider()
    with patch.object(server, 'get_config', return_value=(provider, 'key')):
        def ask(_):
            body = {'model': 'pvg-test-model', 'messages': [{'role': 'user', 'content': QUESTION}]}
            return server.app.test_client().post(CHAT, json=body).get_json()['usage']['completion_tokens']
        with ThreadPoolExecutor(8) as pool:
            reported = list(pool.map(ask, range(16)))
    # Every request makes the same calls, at 3 completion tokens each
    assert set(reported) == {3 * len(provider.calls) // 16}


def test_concurrent_requests_do_not_mix():
    def echo(kwargs):
        return re.search(r'token-\d+', str(kwargs['messages'])).group()

    provider = StubProvider(echo)
    with patch.object(server, 'get_config', return_value=(provider, 'key')):
        def ask(i):
            body = {'model': 're2-test-model', 'messages': [{'role': 'user', 'content': f'token-{i}'}]}
            return server.app.test_client().post(CHAT, json=body).get_json()['choices'][0]['message']['content']
        with ThreadPoolExecutor(8) as pool:
            answers = list(pool.map(ask, range(40)))
    assert answers == [f'token-{i}' for i in range(40)]


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
