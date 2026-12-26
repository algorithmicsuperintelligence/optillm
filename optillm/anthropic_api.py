"""
Translation between the Anthropic Messages API and OpenAI chat completions.

Lets Anthropic clients such as Claude Code use optillm by pointing
ANTHROPIC_BASE_URL at it. The server owns the routes; this module only converts
requests and responses.
"""
import json
import uuid
from typing import Any, Dict, Iterator, List, Optional

STOP_REASONS = {
    'stop': 'end_turn',
    'length': 'max_tokens',
    'tool_calls': 'tool_use',
    'function_call': 'tool_use',
    'content_filter': 'refusal',
}
ERROR_TYPES = {400: 'invalid_request_error', 401: 'authentication_error', 403: 'permission_error',
               404: 'not_found_error', 429: 'rate_limit_error'}


class InvalidRequestError(ValueError):
    """The request is not a valid Messages API request."""


def error_body(message: str, status_code: int) -> Dict[str, Any]:
    default = 'invalid_request_error' if 400 <= status_code < 500 else 'api_error'
    return {'type': 'error', 'error': {'type': ERROR_TYPES.get(status_code, default), 'message': message}}


def _blocks(content: Any) -> List[Dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{'type': 'text', 'text': content}]
    if isinstance(content, list) and all(isinstance(block, dict) for block in content):
        return content
    raise InvalidRequestError('content must be a string or a list of content blocks')


def _text(content: Any) -> str:
    parts = []
    for block in _blocks(content):
        kind = block.get('type')
        if kind == 'text':
            parts.append(block.get('text') or '')
        elif kind in ('image', 'document'):
            # optillm approaches work on text; say so instead of dropping it silently
            parts.append(f'[{kind} omitted: not supported]')
    return '\n'.join(part for part in parts if part)


def _convert_message(message: Dict[str, Any]) -> List[Dict[str, Any]]:
    blocks = _blocks(message.get('content'))
    text = _text(blocks)

    if message['role'] == 'assistant':
        converted = {'role': 'assistant', 'content': text or None}
        tool_calls = [{
            'id': block.get('id'),
            'type': 'function',
            'function': {'name': block.get('name'), 'arguments': json.dumps(block.get('input') or {})},
        } for block in blocks if block.get('type') == 'tool_use']
        if tool_calls:
            converted['tool_calls'] = tool_calls
        elif not text:
            converted['content'] = ''
        return [converted]

    # Tool results must directly follow the assistant message that made the calls
    converted = []
    for block in blocks:
        if block.get('type') == 'tool_result':
            result = _text(block.get('content'))
            converted.append({
                'role': 'tool',
                'tool_call_id': block.get('tool_use_id'),
                'content': f'Error: {result}' if block.get('is_error') else result,
            })
    if text or not converted:
        converted.append({'role': 'user', 'content': text})
    return converted


def to_chat_request(data: Any) -> Dict[str, Any]:
    """Convert a Messages API request body to a chat completions request body.

    Only fields with an equivalent are carried over.
    """
    if not isinstance(data, dict):
        raise InvalidRequestError('Request body must be a JSON object')
    if not isinstance(data.get('model'), str) or not data['model']:
        raise InvalidRequestError('model is required')
    messages = data.get('messages')
    if not isinstance(messages, list) or not messages:
        raise InvalidRequestError('messages must be a non-empty list')

    system_parts = [_text(data.get('system'))]
    converted = []
    for message in messages:
        role = message.get('role') if isinstance(message, dict) else None
        if role == 'system':
            # Approaches take a single system prompt
            system_parts.append(_text(message.get('content')))
        elif role in ('user', 'assistant'):
            converted.extend(_convert_message(message))
        else:
            raise InvalidRequestError("each message needs a role of 'user', 'assistant' or 'system'")
    system = '\n\n'.join(part for part in system_parts if part)
    if system:
        converted.insert(0, {'role': 'system', 'content': system})

    request = {'model': data['model'], 'messages': converted, 'stream': False}
    for source, target in (('max_tokens', 'max_completion_tokens'), ('temperature', 'temperature'),
                           ('top_p', 'top_p'), ('optillm_approach', 'optillm_approach')):
        if data.get(source) is not None:
            request[target] = data[source]
    if data.get('stop_sequences'):
        request['stop'] = data['stop_sequences']

    # Anthropic-hosted tools have a versioned type and no input_schema
    tools = [{
        'type': 'function',
        'function': {'name': tool.get('name'), 'description': tool.get('description') or '',
                     'parameters': tool['input_schema']},
    } for tool in data.get('tools') or [] if isinstance(tool, dict) and tool.get('input_schema')]
    if tools:
        request['tools'] = tools
        choice = data.get('tool_choice') or {}
        kind = choice.get('type')
        if kind in ('auto', 'none'):
            request['tool_choice'] = kind
        elif kind == 'any':
            request['tool_choice'] = 'required'
        elif kind == 'tool':
            request['tool_choice'] = {'type': 'function', 'function': {'name': choice.get('name')}}
        if choice.get('disable_parallel_tool_use'):
            request['parallel_tool_calls'] = False
    return request


def _tool_input(arguments: Any) -> Dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    try:
        parsed = json.loads(arguments or '{}')
    except ValueError:
        parsed = None
    # Keep malformed arguments visible to the client instead of failing the turn
    return parsed if isinstance(parsed, dict) else {'arguments': arguments}


def to_message(response: Any, model: str, usage: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Convert an optillm result (text, list of texts or completion dict) to a Message."""
    content, stop_reason = [], 'end_turn'
    if isinstance(response, dict):
        usage = response.get('usage') or usage
        choice = (response.get('choices') or [{}])[0]
        message = choice.get('message') or {}
        if message.get('content'):
            content.append({'type': 'text', 'text': message['content']})
        calls = message.get('tool_calls') or []
        if not calls and message.get('function_call'):
            calls = [{'function': message['function_call']}]
        for call in calls:
            function = call.get('function') or {}
            content.append({'type': 'tool_use', 'id': call.get('id') or f'toolu_{uuid.uuid4().hex}',
                            'name': function.get('name'), 'input': _tool_input(function.get('arguments'))})
        stop_reason = STOP_REASONS.get(choice.get('finish_reason'), 'end_turn')
        if any(block['type'] == 'tool_use' for block in content):
            stop_reason = 'tool_use'
    else:
        texts = response if isinstance(response, list) else [response]
        content = [{'type': 'text', 'text': str(text)} for text in texts if text]

    usage = usage or {}
    return {
        'id': f'msg_{uuid.uuid4().hex}',
        'type': 'message',
        'role': 'assistant',
        'model': model,
        'content': content,
        'stop_reason': stop_reason,
        'stop_sequence': None,
        'usage': {'input_tokens': usage.get('prompt_tokens') or 0,
                  'output_tokens': usage.get('completion_tokens') or 0},
    }


def stream_message(message: Dict[str, Any]) -> Iterator[str]:
    """Yield a complete Message as Messages API server-sent events."""
    def event(kind, **data):
        return f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n"

    yield event('message_start', message={**message, 'content': [], 'stop_reason': None,
                                          'usage': {**message['usage'], 'output_tokens': 0}})
    for index, block in enumerate(message['content']):
        if block['type'] == 'tool_use':
            start = {**block, 'input': {}}
            delta = {'type': 'input_json_delta', 'partial_json': json.dumps(block['input'])}
        else:
            start = {'type': 'text', 'text': ''}
            delta = {'type': 'text_delta', 'text': block['text']}
        yield event('content_block_start', index=index, content_block=start)
        yield event('content_block_delta', index=index, delta=delta)
        yield event('content_block_stop', index=index)
    yield event('message_delta', delta={'stop_reason': message['stop_reason'], 'stop_sequence': None},
                usage=message['usage'])
    yield event('message_stop')


def estimate_tokens(request: Dict[str, Any]) -> int:
    """Rough token count of a converted request (about 4 characters per token)."""
    text = json.dumps([request['messages'], request.get('tools') or []], ensure_ascii=False)
    return max(1, len(text) // 4)
