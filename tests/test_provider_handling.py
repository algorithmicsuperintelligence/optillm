#!/usr/bin/env python3
"""
Tests for how provider calls are counted, limited, retried and reported.

All tests are offline; provider clients are stubs.
"""

import json
import os
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optillm import litellm_wrapper, server
from optillm.plugins.proxy.client import ProxyClient
from optillm.plugins.spl.evaluation import refine_strategy
from optillm.provider_client import ProviderClient, response_text, set_max_concurrent_calls


class StubProvider:
    def __init__(self, prompt_tokens=5):
        self.prompt_tokens_per_call = prompt_tokens
        self.active = self.peak = 0
        self.lock = threading.Lock()
        self.chat = self.completions = self

    def create(self, **kwargs):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(0.02)
        with self.lock:
            self.active -= 1
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='ok'), finish_reason='stop')],
            usage=SimpleNamespace(prompt_tokens=self.prompt_tokens_per_call, completion_tokens=2))


def call_in_parallel(client, count):
    threads = [threading.Thread(target=client.chat.completions.create) for _ in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def test_client_counts_prompt_tokens_and_keeps_the_provider_type():
    provider = StubProvider()
    client = ProviderClient(provider)
    call_in_parallel(client, 6)
    assert client.prompt_tokens == 30
    assert provider.peak > 1
    assert isinstance(client, StubProvider)
    assert client.prompt_tokens_per_call == 5


def test_concurrent_calls_are_limited_across_requests():
    provider = StubProvider()
    set_max_concurrent_calls(2)
    try:
        first, second = ProviderClient(provider), ProviderClient(provider)
        threads = [threading.Thread(target=call_in_parallel, args=(c, 4)) for c in (first, second)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        set_max_concurrent_calls(0)
    assert provider.peak == 2


@pytest.mark.parametrize('response', [
    SimpleNamespace(choices=[]), SimpleNamespace(choices=None),
    SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))]),
])
def test_empty_responses_raise_a_clear_error(response):
    with pytest.raises(ValueError, match='coc: the provider returned an empty response'):
        response_text(response, 'coc')


def test_spl_refinement_reads_the_response():
    from optillm.plugins.spl.strategy import Strategy
    strategy = Strategy(strategy_id='s', problem_type='math', strategy_text='old', examples=[])
    client = MagicMock()
    client.chat.completions.create.return_value.choices = [MagicMock(message=MagicMock(content='new text'))]
    assert refine_strategy(strategy, 'problem', 'answer', 'thinking', client, 'm').strategy_text == 'new text'


# Usage

def chat(body=None, path='/v1/chat/completions', result=('Answer', 4)):
    def execute(n, approaches, operation, system_prompt, initial_query, client, *args):
        client.chat.completions.create()
        client.chat.completions.create()
        return result
    body = {'model': 'moa-m', 'messages': [{'role': 'user', 'content': 'Hi'}], 'prompt': 'Hi', **(body or {})}
    with patch.dict(server.server_config, {'optillm_api_key': '', 'approach': 'auto'}), \
            patch.object(server, 'get_config', return_value=(StubProvider(), 'k')), \
            patch.object(server, 'execute_n_times', side_effect=execute):
        return server.app.test_client().post(path, json=body)


@pytest.mark.parametrize('path', ['/v1/chat/completions', '/v1/completions'])
def test_usage_has_all_fields(path):
    usage = chat(path=path).get_json()['usage']
    assert (usage['prompt_tokens'], usage['completion_tokens'], usage['total_tokens']) == (10, 4, 14)
    assert usage['completion_tokens_details'] == {'reasoning_tokens': 0}


@pytest.mark.parametrize('options,expected', [({'include_usage': True}, True), (None, False)])
def test_streamed_usage_is_sent_only_when_requested(options, expected):
    text = chat({'stream': True, 'stream_options': options}).get_data(as_text=True)
    lines = [line[len('data: '):] for line in text.splitlines() if line.startswith('data: ')]
    assert lines[-1] == '[DONE]'
    last = json.loads(lines[-2])
    assert ('usage' in last) is expected
    if expected:
        assert last['choices'] == [] and last['usage']['total_tokens'] == 14


def test_streamed_passthrough_keeps_logprobs():
    logprobs = {'content': [{'token': 'a', 'logprob': -0.1}]}
    for choice in ({'message': {'content': 'a'}, 'logprobs': logprobs},
                   {'message': {'content': 'a', 'logprobs': logprobs}}):
        first = next(server.generate_streaming_completion({'choices': [choice]}, 'm'))
        assert json.loads(first[len('data: '):])['choices'][0]['logprobs'] == logprobs


# Retries

class Throttled(Exception):
    def __init__(self, status_code):
        super().__init__('provider error')
        self.status_code = status_code


@pytest.mark.parametrize('status,retries,calls', [(429, 2, 3), (503, 1, 2), (429, 0, 1), (400, 2, 1)])
def test_litellm_retries(status, retries, calls):
    with patch.dict(server.server_config, {'max_retries': retries}), \
            patch.object(litellm_wrapper.time, 'sleep'), \
            patch.object(litellm_wrapper, 'completion', side_effect=Throttled(status)) as completion:
        with pytest.raises(Throttled):
            litellm_wrapper._completion_with_retries(model='m')
    assert completion.call_count == calls


def test_retry_and_concurrency_options(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['optillm', '--max-retries', '5', '--max-concurrent-calls', '3'])
    args = server.parse_args()
    assert (args.max_retries, args.max_concurrent_calls) == (5, 3)


# Proxy plugin

def proxy_client(failing):
    config = {
        'providers': [
            {'name': name, 'base_url': 'http://localhost:1/v1', 'api_key': 'k', 'fallback_only': name == 'backup'}
            for name in ('one', 'two', 'backup')],
        'routing': {'health_check': {'enabled': False}},
    }
    default = MagicMock()
    client = ProxyClient(config, fallback_client=default)
    calls = []

    def create_for(name):
        def create(**kwargs):
            calls.append(name)
            if name in failing:
                raise RuntimeError(f'{name} down')
            return name
        return create

    for provider in client.providers:
        provider._client = MagicMock()
        provider._client.chat.completions.create.side_effect = create_for(provider.name)
    return client, default, calls


def test_proxy_uses_fallback_only_providers_after_primaries_fail():
    client, default, calls = proxy_client(failing={'one', 'two'})
    assert client.chat.completions.create(model='m', messages=[]) == 'backup'
    assert sorted(calls) == ['backup', 'one', 'two']
    default.chat.completions.create.assert_not_called()


def test_proxy_uses_the_default_client_last():
    client, default, calls = proxy_client(failing={'one', 'two', 'backup'})
    client.chat.completions.create(model='m', messages=[])
    assert calls[-1] == 'backup' and len(calls) == 3
    default.chat.completions.create.assert_called_once()


def test_proxy_does_not_use_fallback_providers_needlessly():
    client, _, calls = proxy_client(failing=set())
    client.chat.completions.create(model='m', messages=[])
    assert 'backup' not in calls


# Local inference

def test_local_generations_do_not_overlap_on_one_model():
    pytest.importorskip('torch')
    from optillm.inference import _one_generation_per_model
    active, peak, lock = {}, {}, threading.Lock()

    @_one_generation_per_model
    def create(self, messages, model):
        base = model.split('+')[0]
        with lock:
            active[base] = active.get(base, 0) + 1
            peak[base] = max(peak.get(base, 0), active[base])
            peak['all'] = max(peak.get('all', 0), sum(active.values()))
        time.sleep(0.05)
        with lock:
            active[base] -= 1

    threads = [threading.Thread(target=create, args=(None, [], model))
               for model in ('a', 'a+lora', 'a', 'b')]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    # One at a time per model; different models may still run together
    assert peak['a'] == 1 and peak['all'] == 2


def test_stop_sequences_are_checked_per_completion():
    torch = pytest.importorskip('torch')
    from optillm.inference import InferencePipeline
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: {'END': [8, 9], 'X': [7]}[text])
    criteria = InferencePipeline._create_stopping_criteria(SimpleNamespace(tokenizer=tokenizer), ['END', 'X'], 2)
    # The prompt [8, 9] is itself a stop sequence and must not count
    assert criteria(torch.tensor([[8, 9], [8, 9]]), None).tolist() == [False, False]
    assert criteria(torch.tensor([[8, 9, 1], [8, 9, 7]]), None).tolist() == [False, True]
    assert criteria(torch.tensor([[8, 9, 1, 8, 9], [8, 9, 1, 2, 3]]), None).tolist() == [True, False]


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
