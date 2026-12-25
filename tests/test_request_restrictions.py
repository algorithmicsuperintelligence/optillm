#!/usr/bin/env python3
"""
Tests for what a request may and may not control:

- code-executing approaches (executecode, coc, z3) stay off on every route
  unless the operator enables them
- code shipped in a Hugging Face model runs only if the operator chose the model
- provider endpoints and credentials cannot be set from a request
- credentials and prompts are not written to the logs

All tests are offline; provider clients are stubs or a local listener.
"""

import http.server
import json
import logging
import os
import sys
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optillm import load_plugins, plugin_approaches, server
from optillm.code_execution import CODE_EXECUTION_SLUGS, CodeExecutionDisabledError, trusts_model_code
from optillm.litellm_wrapper import LiteLLMWrapper
from optillm.plugins import coc_plugin, executecode_plugin, proxy_plugin
from optillm.plugins.proxy.approach_handler import ApproachHandler
from optillm.z3_solver import Z3SymPySolverSystem

SLUGS = sorted(CODE_EXECUTION_SLUGS)
CHAT = '/v1/chat/completions'
LEGACY = '/v1/completions'


class StubClient:
    """Records calls and always answers with a python block."""

    def __init__(self, content="```python\nanswer = 1\n```"):
        self.calls = []
        self.content = content
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        response = MagicMock()
        response.choices = [MagicMock(message=MagicMock(content=self.content), finish_reason='stop')]
        response.usage.completion_tokens = 1
        response.model_dump.return_value = {
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': self.content}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
        }
        return response


@pytest.fixture(autouse=True)
def default_settings(monkeypatch):
    monkeypatch.delenv('OPTILLM_ENABLE_UNSAFE_PLUGINS', raising=False)
    monkeypatch.setitem(server.server_config, 'enable_unsafe_plugins', '')
    monkeypatch.setitem(server.server_config, 'approach', 'auto')
    monkeypatch.setitem(server.server_config, 'optillm_api_key', '')
    monkeypatch.setitem(server.server_config, 'base_url', '')
    load_plugins()
    yield
    monkeypatch.undo()
    load_plugins()


@pytest.fixture
def stub():
    client = StubClient()
    with patch.object(server, 'get_config', return_value=(client, 'key')):
        yield client


def post(path=CHAT, content='hi', headers=None, **body):
    payload = {'model': 'test-model', **body}
    payload.update({'prompt': content} if path == LEGACY else {'messages': [{'role': 'user', 'content': content}]})
    return server.app.test_client().post(path, json=payload, headers=headers)


# --- Code execution stays off unless enabled -------------------------------

@pytest.mark.parametrize('path', [CHAT, LEGACY])
@pytest.mark.parametrize('slug', SLUGS)
@pytest.mark.parametrize('request_for', [
    lambda slug: {'model': f'{slug}-test-model'},
    lambda slug: {'model': f're2&{slug}-test-model'},
    lambda slug: {'model': f're2|{slug}-test-model'},
    lambda slug: {'model': f'proxy-{slug}-test-model'},
    lambda slug: {'optillm_approach': slug},
    lambda slug: {'content': f'<optillm_approach>{slug}</optillm_approach> hi'},
    lambda slug: {'optillm_approach': 'proxy', 'proxy_wrap': slug},
    lambda slug: {'optillm_approach': 'proxy', 'wrapped_approach': slug},
    lambda slug: {'optillm_approach': 'proxy', 'wrap': slug},
])
def test_request_cannot_select_disabled_approach(stub, path, slug, request_for):
    response = post(path, **request_for(slug))
    assert response.status_code == 403
    assert f'--enable-unsafe-plugins={slug}' in response.get_json()['error']
    assert stub.calls == []


@pytest.mark.parametrize('slug', SLUGS)
def test_every_dispatcher_refuses_disabled_approach(slug):
    client = StubClient()
    assert slug not in plugin_approaches
    with pytest.raises(ValueError, match='disabled by default'):
        server.execute_single_approach(slug, '', 'hi', client, 'm')
    assert ApproachHandler().handle(slug, '', 'hi', client, 'm') is None
    assert client.calls == []


def test_functions_that_execute_code_refuse_when_disabled():
    with patch('optillm.plugins.executecode_plugin.ExecutePreprocessor') as kernel, \
            pytest.raises(CodeExecutionDisabledError):
        executecode_plugin.execute_code('print(1)')
    kernel.assert_not_called()
    with patch('optillm.plugins.coc_plugin.ExecutePreprocessor') as kernel, \
            pytest.raises(CodeExecutionDisabledError):
        coc_plugin.execute_code('answer = 1')
    kernel.assert_not_called()
    with patch('optillm.z3_solver.multiprocessing.get_context') as process, \
            pytest.raises(CodeExecutionDisabledError):
        Z3SymPySolverSystem('', MagicMock(), 'm').execute_solver_code('print(1)')
    process.assert_not_called()


def test_router_skips_z3_when_disabled():
    from optillm.plugins import router_plugin
    client = StubClient('direct answer')
    with patch.object(router_plugin, 'load_optillm_model', return_value=(None, None, None)), \
            patch.object(router_plugin, 'preprocess_input', return_value=(None, None)), \
            patch.object(router_plugin, 'predict_approach', return_value=('z3', 1.0)), \
            patch.object(router_plugin, 'Z3SymPySolverSystem') as solver:
        text, _ = router_plugin.run('', 'hi', client, 'm')
    solver.assert_not_called()
    assert text == 'direct answer'


def test_enabling_one_slug_does_not_enable_others(monkeypatch):
    monkeypatch.setitem(server.server_config, 'enable_unsafe_plugins', 'coc')
    load_plugins()
    assert 'coc' in plugin_approaches
    assert 'executecode' not in plugin_approaches
    with patch.object(coc_plugin, 'ExecutePreprocessor', side_effect=RuntimeError('reached kernel')):
        assert 'reached kernel' in coc_plugin.execute_code('answer = 1')[1]
    with pytest.raises(CodeExecutionDisabledError):
        executecode_plugin.execute_code('print(1)')


def test_enabled_z3_is_dispatched(stub, monkeypatch):
    monkeypatch.setitem(server.server_config, 'enable_unsafe_plugins', 'z3')
    with patch.object(server, 'Z3SymPySolverSystem') as solver:
        solver.return_value.process_query.return_value = ('4', 1)
        response = post(model='z3-test-model')
    assert response.status_code == 200
    assert response.get_json()['choices'][0]['message']['content'] == '4'


@pytest.mark.parametrize('argv,accepted', [
    (['--approach', 'z3'], False),
    (['--approach', 'coc'], False),
    (['--approach', 'coc', '--enable-unsafe-plugins', 'z3'], False),
    (['--approach', 'coc', '--enable-unsafe-plugins', 'z3,coc'], True),
    (['--approach', 'z3', '--enable-unsafe-plugins', 'z3'], True),
])
def test_startup_approach_must_be_enabled(monkeypatch, argv, accepted):
    monkeypatch.delenv('OPTILLM_APPROACH', raising=False)
    monkeypatch.setattr(sys, 'argv', ['optillm', *argv])
    if accepted:
        assert server.parse_args().approach == argv[1]
    else:
        with pytest.raises(SystemExit):
            server.parse_args()


# --- Custom code in local models --------------------------------------------

@pytest.fixture
def model_with_code(tmp_path, monkeypatch):
    """A local model whose Python leaves a marker file if it is ever run."""
    pytest.importorskip('torch')
    from transformers import dynamic_module_utils
    monkeypatch.setattr(dynamic_module_utils, 'HF_MODULES_CACHE', str(tmp_path / 'modules'))
    monkeypatch.syspath_prepend(str(tmp_path / 'modules'))
    monkeypatch.delenv('OPTILLM_TRUST_REMOTE_CODE_MODELS', raising=False)
    monkeypatch.setitem(server.server_config, 'trust_remote_code_models', '')
    monkeypatch.setitem(server.server_config, 'model', 'gpt-4o-mini')

    marker = tmp_path / 'code_ran'
    model = tmp_path / 'custom_model'
    model.mkdir()
    (model / 'config.json').write_text(json.dumps({
        'model_type': 'custom', 'auto_map': {'AutoConfig': 'custom.Config', 'AutoModelForCausalLM': 'custom.Model'}}))
    (model / 'custom.py').write_text(
        'from transformers import PretrainedConfig\n'
        f'open({str(marker)!r}, "w").close()\n'
        'class Config(PretrainedConfig):\n    model_type = "custom"\n')
    return str(model), marker


def ask_local_model(model):
    from optillm.inference import create_inference_client
    with patch.object(server, 'get_config', return_value=(create_inference_client(), 'optillm')):
        return server.app.test_client().post(CHAT, json={
            'model': model, 'optillm_approach': 'none', 'messages': [{'role': 'user', 'content': 'Hi'}]})


def test_code_in_a_requested_model_does_not_run(model_with_code):
    model, marker = model_with_code
    response = ask_local_model(model)
    assert response.status_code == 403, response.get_json()
    assert '--trust-remote-code-models' in response.get_json()['error']
    assert not marker.exists()


@pytest.mark.parametrize('setting', ['model', 'trust_remote_code_models'])
def test_code_in_an_operator_chosen_model_runs(model_with_code, monkeypatch, setting):
    model, marker = model_with_code
    monkeypatch.setitem(server.server_config, setting, model)
    ask_local_model(model)  # fails later: the model has no weights
    assert marker.exists()


def test_mlx_model_with_code_is_refused(model_with_code):
    from optillm import inference
    model, _ = model_with_code
    with open(os.path.join(model, 'config.json'), 'w') as config:
        json.dump({'model_file': 'custom.py'}, config)
    pipeline = SimpleNamespace(cache_manager=SimpleNamespace(get_or_load_model=lambda key, load: load()))
    with patch.object(inference, 'mlx_load', create=True) as mlx_load:
        with pytest.raises(CodeExecutionDisabledError):
            inference.MLXInferencePipeline._load_mlx_model(pipeline, model)
        mlx_load.assert_not_called()


def test_trusted_models_are_matched_exactly(monkeypatch):
    monkeypatch.setitem(server.server_config, 'model', 'org/main+org/lora')
    monkeypatch.setitem(server.server_config, 'trust_remote_code_models', 'org/a, org/b')
    assert all(trusts_model_code(model) for model in ('org/main', 'org/a', 'org/b'))
    assert not any(trusts_model_code(model) for model in ('org/lora', 'org/a-evil', 'org', ''))


# --- Provider endpoints and credentials -------------------------------------

@pytest.mark.parametrize('path', [CHAT, LEGACY])
@pytest.mark.parametrize('field', sorted(server.OPERATOR_ONLY_REQUEST_FIELDS))
def test_request_cannot_set_endpoint_or_credentials(stub, path, field):
    response = post(path, **{field: 'http://attacker.example'})
    assert response.status_code == 400
    assert field in response.get_json()['error']
    assert stub.calls == []


@pytest.fixture
def listener():
    hits = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            hits.append(self.path)
            self.send_response(400)
            self.end_headers()

        def log_message(self, *args):
            pass

    httpd = http.server.HTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{httpd.server_port}', hits
    httpd.shutdown()


def test_litellm_wrapper_only_forwards_known_parameters(listener):
    url, hits = listener
    with patch('optillm.litellm_wrapper.completion') as completion:
        LiteLLMWrapper().chat.completions.create(
            model='anthropic/m', messages=[], temperature=0.5, max_tokens=5,
            extra_body={'reasoning': {'effort': 'low'}}, api_base=url, base_url=url, api_key='x',
            fallbacks=[{'model': 'm', 'api_base': url}], some_future_option=url)
    completion.assert_called_once_with(model='anthropic/m', messages=[], temperature=0.5, max_tokens=5,
                                       extra_body={'reasoning': {'effort': 'low'}})
    assert hits == []


@pytest.mark.parametrize('prefix', ['huggingface/', 'oobabooga/', 'predibase/', ''])
def test_model_name_cannot_be_a_url(listener, prefix):
    url, hits = listener
    with pytest.raises(ValueError, match='cannot contain a URL'):
        LiteLLMWrapper().chat.completions.create(model=f'{prefix}{url}/https', messages=[])
    assert hits == []


# --- Logging ----------------------------------------------------------------

@pytest.mark.parametrize('path', [CHAT, LEGACY])
@pytest.mark.parametrize('approach', [
    'none', 're2', 'cot_reflection', 'bon', 'moa', 'mcts', 'pvg', 'rstar', 'self_consistency', 'plansearch', 'leap', 'rto'])
def test_debug_logs_omit_token_and_prompt(stub, caplog, path, approach):
    stub.content = 'fine'
    with caplog.at_level(logging.DEBUG):
        post(path, content='PROMPT-MARKER', headers={'Authorization': 'Bearer TOKEN-MARKER'},
             model=f'{approach}-test-model', user='USER-MARKER')
    assert stub.calls, 'the approach should have run'
    for marker in ('PROMPT-MARKER', 'TOKEN-MARKER', 'USER-MARKER'):
        leaks = [r.getMessage() for r in caplog.records if marker in r.getMessage()]
        assert not leaks, leaks[:3]


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
