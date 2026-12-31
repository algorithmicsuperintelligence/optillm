#!/usr/bin/env python3
"""
Tests for the Anthropic Messages API endpoints (/v1/messages).

All tests are offline; the provider client is a stub.
"""

import json
import os
import sys
from unittest.mock import patch

import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optillm import server
from optillm.anthropic_api import InvalidRequestError, to_chat_request, to_message

MESSAGES = '/v1/messages'
WEATHER_TOOL = {'name': 'get_weather', 'description': 'Weather', 'input_schema': {'type': 'object', 'properties': {}}}


class StubProvider:
    def __init__(self, message=None, finish_reason='stop', error=None):
        self.calls = []
        self.message = message or {'role': 'assistant', 'content': 'Hello'}
        self.finish_reason = finish_reason
        self.error = error
        self.chat = self.completions = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return {'choices': [{'index': 0, 'message': self.message, 'finish_reason': self.finish_reason}],
                'usage': {'prompt_tokens': 7, 'completion_tokens': 3, 'total_tokens': 10}}


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setitem(server.server_config, 'approach', 'none')
    monkeypatch.setitem(server.server_config, 'optillm_api_key', '')
    monkeypatch.setitem(server.server_config, 'base_url', '')


def post(provider, body, path=MESSAGES, headers=None):
    body = {'model': 'm', 'max_tokens': 50, 'messages': [{'role': 'user', 'content': 'Hi'}], **body}
    with patch.object(server, 'get_config', return_value=(provider, 'server-key')):
        return server.app.test_client().post(path, json=body, headers=headers)


def events(response):
    parsed = []
    for part in response.get_data(as_text=True).strip().split('\n\n'):
        name, data = part.split('\n')
        data = json.loads(data[len('data: '):])
        assert name == f"event: {data['type']}"
        parsed.append(data)
    return parsed


def test_text_response():
    provider = StubProvider()
    response = post(provider, {'system': [{'type': 'text', 'text': 'Be brief'}], 'stop_sequences': ['END']})
    body = response.get_json()
    assert response.status_code == 200
    assert body['type'] == 'message' and body['role'] == 'assistant' and body['model'] == 'm'
    assert body['content'] == [{'type': 'text', 'text': 'Hello'}]
    assert body['stop_reason'] == 'end_turn'
    assert body['usage'] == {'input_tokens': 7, 'output_tokens': 3}
    call = provider.calls[0]
    assert call['messages'] == [{'role': 'system', 'content': 'Be brief'}, {'role': 'user', 'content': 'Hi'}]
    assert call['stop'] == ['END']
    assert call['max_completion_tokens'] == 50


def test_tool_use_response():
    message = {'role': 'assistant', 'content': None, 'tool_calls': [
        {'id': 'call_1', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': '{"city": "Paris"}'}}]}
    provider = StubProvider(message, 'tool_calls')
    body = post(provider, {'tools': [WEATHER_TOOL], 'tool_choice': {'type': 'any'}}).get_json()
    assert body['stop_reason'] == 'tool_use'
    assert body['content'] == [{'type': 'tool_use', 'id': 'call_1', 'name': 'get_weather', 'input': {'city': 'Paris'}}]
    assert provider.calls[0]['tools'][0]['function']['parameters'] == WEATHER_TOOL['input_schema']
    assert provider.calls[0]['tool_choice'] == 'required'


def test_legacy_function_call_becomes_tool_use():
    message = {'role': 'assistant', 'content': None, 'tool_calls': None,
               'function_call': {'name': 'get_weather', 'arguments': '{"city":"Paris"}'}}
    body = post(StubProvider(message, 'function_call'), {'tools': [WEATHER_TOOL]}).get_json()
    assert body['stop_reason'] == 'tool_use'
    block, = body['content']
    assert block['type'] == 'tool_use' and block['id']
    assert block['name'] == 'get_weather' and block['input'] == {'city': 'Paris'}


def test_tool_result_conversation():
    converted = to_chat_request({'model': 'm', 'messages': [
        {'role': 'user', 'content': 'Weather?'},
        {'role': 'assistant', 'content': [
            {'type': 'thinking', 'thinking': 'private', 'signature': 's'},
            {'type': 'tool_use', 'id': 't1', 'name': 'get_weather', 'input': {'city': 'Paris'}}]},
        {'role': 'user', 'content': [
            {'type': 'tool_result', 'tool_use_id': 't1', 'content': [{'type': 'text', 'text': 'timeout'}], 'is_error': True},
            {'type': 'text', 'text': 'Try again'}]},
    ]})['messages']
    assert [m['role'] for m in converted] == ['user', 'assistant', 'tool', 'user']
    assert converted[1]['content'] is None
    assert json.loads(converted[1]['tool_calls'][0]['function']['arguments']) == {'city': 'Paris'}
    assert converted[2] == {'role': 'tool', 'tool_call_id': 't1', 'content': 'Error: timeout'}
    assert 'private' not in json.dumps(converted)


def test_streaming_events():
    message = {'role': 'assistant', 'content': 'Checking', 'tool_calls': [
        {'id': 'call_1', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': '{"city": "Paris"}'}}]}
    response = post(StubProvider(message, 'tool_calls'), {'stream': True, 'tools': [WEATHER_TOOL]})
    assert response.mimetype == 'text/event-stream'
    stream = events(response)
    block = ['content_block_start', 'content_block_delta', 'content_block_stop']
    assert [e['type'] for e in stream] == ['message_start', *block, *block, 'message_delta', 'message_stop']
    assert stream[0]['message']['content'] == []
    assert stream[2]['delta'] == {'type': 'text_delta', 'text': 'Checking'}
    assert json.loads(stream[5]['delta']['partial_json']) == {'city': 'Paris'}
    assert stream[-2]['delta']['stop_reason'] == 'tool_use'
    assert stream[-2]['usage']['output_tokens'] == 3


def test_approach_from_model_prefix():
    provider = StubProvider()
    with patch.dict(server.server_config, {'approach': 'auto'}), \
            patch.object(server, 'execute_n_times', return_value=('Optimized', 11)) as execute:
        body = post(provider, {'model': 'moa-m'}).get_json()
    assert execute.call_args.args[1] == ['moa']
    assert body['content'] == [{'type': 'text', 'text': 'Optimized'}]
    assert body['usage']['output_tokens'] == 11


@pytest.mark.parametrize('body', [
    {'messages': []}, {'messages': 'Hi'}, {'messages': [{'role': 'tool', 'content': 'x'}]},
    {'messages': [{'role': 'user', 'content': 5}]}, {'model': ''}, {'max_tokens': None},
])
def test_invalid_requests(body):
    provider = StubProvider()
    response = post(provider, body)
    assert response.status_code == 400
    assert response.get_json()['error']['type'] == 'invalid_request_error'
    assert provider.calls == []


def test_non_object_body():
    with pytest.raises(InvalidRequestError):
        to_chat_request(['x'])


def test_provider_error_shape():
    response = post(StubProvider(error=RuntimeError('boom')), {})
    assert response.status_code == 500
    assert response.get_json() == {'type': 'error', 'error': {'type': 'api_error', 'message': 'boom'}}


def test_disabled_approach_is_a_permission_error():
    with patch.dict(server.server_config, {'enable_unsafe_plugins': '', 'approach': 'auto'}), \
            patch.dict(os.environ, {'OPTILLM_ENABLE_UNSAFE_PLUGINS': ''}):
        response = post(StubProvider(), {'model': 'z3-m'})
    assert response.status_code == 403
    assert response.get_json()['error']['type'] == 'permission_error'


@pytest.mark.parametrize('headers,status', [
    ({'x-api-key': 'secret'}, 200), ({'Authorization': 'Bearer secret'}, 200),
    ({'x-api-key': 'wrong'}, 401), ({'x-api-key': 'wröng'}, 401), ({}, 401),
])
def test_authentication(headers, status):
    with patch.dict(server.server_config, {'optillm_api_key': 'secret'}):
        response = post(StubProvider(), {}, headers=headers)
    assert response.status_code == status
    if status == 401:
        assert response.get_json()['error']['type'] == 'authentication_error'


def test_x_api_key_is_only_for_the_messages_api():
    with patch.dict(server.server_config, {'optillm_api_key': 'secret'}):
        response = post(StubProvider(), {}, path='/v1/chat/completions', headers={'x-api-key': 'secret'})
    assert response.status_code == 401


def test_client_key_is_not_used_for_the_provider():
    with patch.object(server, 'OpenAI') as openai:
        assert post(StubProvider(), {}, headers={'Authorization': 'Bearer sk-ant-client'}).status_code == 200
    openai.assert_not_called()


def test_count_tokens():
    provider = StubProvider()
    short = post(provider, {}, path=MESSAGES + '/count_tokens').get_json()['input_tokens']
    long = post(provider, {'system': 'x' * 4000}, path=MESSAGES + '/count_tokens').get_json()['input_tokens']
    assert 0 < short < 1000 < long
    assert provider.calls == []


def test_malformed_tool_arguments_are_kept():
    message = to_message({'choices': [{'message': {'tool_calls': [
        {'id': '1', 'function': {'name': 'f', 'arguments': '{"a": '}}]}}]}, 'm')
    assert message['content'][0]['input'] == {'arguments': '{"a": '}


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
