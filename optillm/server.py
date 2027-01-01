import argparse
import logging
import os
import secrets
import time
import traceback
import uuid
from pathlib import Path
from flask import Flask, request, jsonify
from cerebras.cloud.sdk import Cerebras
from openai import AzureOpenAI, OpenAI
from flask import Response
import json
import importlib
import glob
import asyncio
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Tuple, Optional, Union, Dict, Any, List
from importlib.metadata import version
from dataclasses import fields

# Import approach modules
from optillm.mcts import chat_with_mcts
from optillm.bon import best_of_n_sampling
from optillm.moa import mixture_of_agents
from optillm.rto import round_trip_optimization
from optillm.self_consistency import advanced_self_consistency_approach
from optillm.pvg import inference_time_pv_game
from optillm.z3_solver import Z3SymPySolverSystem
from optillm.code_execution import CODE_EXECUTION_SLUGS, CodeExecutionDisabledError, disabled_message, is_disabled, parse_slugs
from optillm.rstar import RStar
from optillm.cot_reflection import cot_reflection
from optillm.plansearch import plansearch
from optillm.leap import leap
from optillm.reread import re2_approach
from optillm.cepo.cepo import cepo, CepoConfig, init_cepo_config
from optillm.mars import multi_agent_reasoning_system
from optillm.batching import RequestBatcher, BatchingError
from optillm.conversation_logger import ConversationLogger
from optillm.provider_client import ProviderClient, set_max_concurrent_calls
from optillm import anthropic_api
import optillm.conversation_logger

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
logging_levels = {
    "notset": logging.NOTSET,
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
}

# Initialize Flask app
app = Flask(__name__)

# Global request batcher (initialized in main() if batch mode enabled)
request_batcher = None

# Global conversation logger (initialized in main() if logging enabled)
conversation_logger = None

def get_config():
    import httpx

    API_KEY = None
    max_retries = server_config.get('max_retries', 2)

    # Create httpx client with SSL configuration
    ssl_verify = server_config.get('ssl_verify', True)
    ssl_cert_path = server_config.get('ssl_cert_path', '')

    # Determine SSL verification setting
    if not ssl_verify:
        logger.warning("SSL certificate verification is DISABLED. This is insecure and should only be used for development.")
        http_client = httpx.Client(verify=False)
    elif ssl_cert_path:
        logger.info(f"Using custom CA certificate bundle: {ssl_cert_path}")
        http_client = httpx.Client(verify=ssl_cert_path)
    else:
        http_client = httpx.Client(verify=True)

    if os.environ.get("OPTILLM_API_KEY"):
        # Use local inference engine
        from optillm.inference import create_inference_client
        API_KEY = os.environ.get("OPTILLM_API_KEY")
        default_client = create_inference_client()
    # Cerebras, OpenAI, Azure, or LiteLLM API configuration
    elif os.environ.get("CEREBRAS_API_KEY"):
        API_KEY = os.environ.get("CEREBRAS_API_KEY")
        base_url = server_config['base_url']
        if base_url != "":
            default_client = Cerebras(api_key=API_KEY, base_url=base_url, http_client=http_client, max_retries=max_retries)
        else:
            default_client = Cerebras(api_key=API_KEY, http_client=http_client, max_retries=max_retries)
    elif os.environ.get("OPENAI_API_KEY"):
        API_KEY = os.environ.get("OPENAI_API_KEY")
        base_url = server_config['base_url']
        if base_url != "":
            default_client = OpenAI(api_key=API_KEY, base_url=base_url, http_client=http_client, max_retries=max_retries)
            logger.info(f"Created OpenAI client with base_url: {base_url}")
        else:
            default_client = OpenAI(api_key=API_KEY, http_client=http_client, max_retries=max_retries)
            logger.info("Created OpenAI client without base_url")
    elif os.environ.get("AZURE_OPENAI_API_KEY"):
        API_KEY = os.environ.get("AZURE_OPENAI_API_KEY")
        API_VERSION = os.environ.get("AZURE_API_VERSION")
        AZURE_ENDPOINT = os.environ.get("AZURE_API_BASE")
        if API_KEY is not None:
            default_client = AzureOpenAI(
                api_key=API_KEY,
                api_version=API_VERSION,
                azure_endpoint=AZURE_ENDPOINT,
                http_client=http_client,
                max_retries=max_retries
            )
        else:
            from azure.identity import DefaultAzureCredential, get_bearer_token_provider
            azure_credential = DefaultAzureCredential()
            token_provider = get_bearer_token_provider(azure_credential, "https://cognitiveservices.azure.com/.default")
            default_client = AzureOpenAI(
                api_version=API_VERSION,
                azure_endpoint=AZURE_ENDPOINT,
                azure_ad_token_provider=token_provider,
                http_client=http_client,
                max_retries=max_retries
            )
    else:
        # Import the LiteLLM wrapper
        from optillm.litellm_wrapper import LiteLLMWrapper
        default_client = LiteLLMWrapper()
        logger.info("Created LiteLLMWrapper as fallback")
    logger.info(f"Client type: {type(default_client)}")
    return default_client, API_KEY

def count_reasoning_tokens(text: str, tokenizer=None) -> int:
    """
    Count tokens within <think>...</think> tags in the given text.

    Args:
        text: The text to analyze
        tokenizer: Optional tokenizer instance for precise counting

    Returns:
        Number of reasoning tokens (0 if no think tags found)
    """
    if not text or not isinstance(text, str):
        return 0

    # Extract all content within <think>...</think> tags
    # Handle both complete and truncated think blocks

    # First, find all complete <think>...</think> blocks
    complete_pattern = r'<think>(.*?)</think>'
    complete_matches = re.findall(complete_pattern, text, re.DOTALL)

    # Then check for unclosed <think> tag (truncated response)
    # This finds <think> that doesn't have a matching </think> after it
    truncated_pattern = r'<think>(?!.*</think>)(.*)$'
    truncated_match = re.search(truncated_pattern, text, re.DOTALL)

    # Combine all thinking content
    thinking_content = ''.join(complete_matches)
    if truncated_match:
        thinking_content += truncated_match.group(1)

    if not thinking_content:
        return 0

    if tokenizer and hasattr(tokenizer, 'encode'):
        # Use tokenizer for precise counting
        try:
            tokens = tokenizer.encode(thinking_content)
            return len(tokens)
        except Exception as e:
            logger.warning(f"Failed to count tokens with tokenizer: {e}")

    # Fallback: rough estimation (4 chars per token on average, minimum 1 token for non-empty content)
    content_length = len(thinking_content.strip())
    return max(1, content_length // 4) if content_length > 0 else 0

# Server configuration
server_config = {
    'approach': 'none',
    'mcts_simulations': 2,
    'mcts_exploration': 0.2,
    'mcts_depth': 1,
    'best_of_n': 3,
    'model': 'gpt-4o-mini',
    'rstar_max_depth': 3,
    'rstar_num_rollouts': 5,
    'rstar_c': 1.4,
    'n': 1,
    'base_url': '',
    'optillm_api_key': '',
    'return_full_response': False,
    'host': '127.0.0.1',  # Default to localhost for security; use 0.0.0.0 to allow external connections
    'port': 8000,
    'log': 'info',
    'ssl_verify': True,
    'ssl_cert_path': '',
    'readurls_allow_internal': False,
    'enable_unsafe_plugins': '',
    'trust_remote_code_models': '',
    'max_retries': 2,
    'max_concurrent_calls': 0,
}

# List of known approaches
known_approaches = ["none", "mcts", "bon", "moa", "rto", "z3", "self_consistency",
                   "pvg", "rstar", "cot_reflection", "plansearch", "leap", "re2", "cepo", "mars"]

plugin_approaches = {}

def normalize_message_content(messages):
    """
    Ensure all message content fields are strings, not lists.
    Some models don't handle list-format content correctly.
    """
    normalized_messages = []
    for message in messages:
        normalized_message = message.copy()
        content = message.get('content', '')

        # Convert list content to string if needed
        if isinstance(content, list):
            # Extract text content from the list
            text_content = ' '.join(
                item.get('text', '') for item in content
                if isinstance(item, dict) and item.get('type') == 'text'
            )
            normalized_message['content'] = text_content

        normalized_messages.append(normalized_message)

    return normalized_messages

def none_approach(
    client: Any,
    model: str,
    original_messages: List[Dict[str, str]],
    request_id: str = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Direct proxy approach that passes through all parameters to the underlying endpoint.

    Args:
        client: OpenAI client instance
        model: Model identifier
        original_messages: Original messages from the request
        request_id: Optional request ID for conversation logging
        **kwargs: Additional parameters to pass through

    Returns:
        Dict[str, Any]: Full OpenAI API response
    """
    # Strip 'none-' prefix from model if present
    if model.startswith('none-'):
        model = model[5:]

    try:
        # Normalize message content to ensure it's always string
        normalized_messages = normalize_message_content(original_messages)

        # Prepare request data for logging
        provider_request = {
            "model": model,
            "messages": normalized_messages,
            **kwargs
        }

        # Make the direct completion call with normalized messages and parameters
        response = client.chat.completions.create(
            model=model,
            messages=normalized_messages,
            **kwargs
        )

        # Convert to dict if it's not already
        response_dict = response.model_dump() if hasattr(response, 'model_dump') else response

        # Log the provider call if conversation logging is enabled
        if conversation_logger and request_id:
            conversation_logger.log_provider_call(request_id, provider_request, response_dict)

        return response_dict

    except Exception as e:
        # Log error if conversation logging is enabled
        if conversation_logger and request_id:
            conversation_logger.log_error(request_id, f"Error in none approach: {str(e)}")
        logger.error(f"Error in none approach: {str(e)}")
        raise

# Approaches and plugins that execute arbitrary code are disabled by default and
# require an explicit opt-in via --enable-unsafe-plugins (see code_execution.py).
UNSAFE_DEFAULT_DISABLED_PLUGINS = CODE_EXECUTION_SLUGS

# Request body fields that would change where a provider call is sent or which
# credentials it carries. Only the operator may set these.
OPERATOR_ONLY_REQUEST_FIELDS = frozenset({
    'api_base', 'base_url', 'api_key', 'api_version', 'organization', 'deployment_id',
    'custom_llm_provider', 'model_list', 'fallbacks', 'context_window_fallback_dict',
    'azure_ad_token', 'azure_endpoint', 'default_headers', 'client', 'http_client',
    'aws_access_key_id', 'aws_secret_access_key', 'aws_session_token',
    'aws_bedrock_runtime_endpoint', 'aws_sts_endpoint', 'aws_web_identity_token',
    'vertex_credentials', 'vertex_ai_credentials', 'litellm_credential_name',
})

# Fields the proxy plugin reads to choose the approach it wraps.
PROXY_WRAP_FIELDS = ('proxy_wrap', 'wrapped_approach', 'wrap')

def load_plugins():
   # Clear existing plugins first but modify the global dict in place
   plugin_approaches.clear()

   # Get installed package plugins directory
   import optillm
   package_plugin_dir = os.path.join(os.path.dirname(optillm.__file__), 'plugins')

   # Get local project plugins directory
   current_dir = os.getcwd() if server_config.get("plugins_dir", "") == "" else server_config["plugins_dir"]
   local_plugin_dir = os.path.join(current_dir, 'optillm', 'plugins')

   plugin_dirs = []

   # Add package plugin dir
   plugin_dirs.append((package_plugin_dir, "package"))

   # Add local plugin dir only if it's different from package dir
   if local_plugin_dir != package_plugin_dir:
       plugin_dirs.append((local_plugin_dir, "local"))

   for plugin_dir, source in plugin_dirs:
       logger.info(f"Looking for {source} plugins in: {plugin_dir}")

       if not os.path.exists(plugin_dir):
           logger.debug(f"{source.capitalize()} plugin directory not found: {plugin_dir}")
           continue

       plugin_files = glob.glob(os.path.join(plugin_dir, '*.py'))
       if not plugin_files:
           logger.debug(f"No plugin files found in {source} directory: {plugin_dir}")
           continue

       logger.info(f"Found {source} plugin files: {plugin_files}")

       for plugin_file in plugin_files:
           try:
               module_name = os.path.basename(plugin_file)[:-3]  # Remove .py extension
               spec = importlib.util.spec_from_file_location(module_name, plugin_file)
               module = importlib.util.module_from_spec(spec)
               spec.loader.exec_module(module)

               if hasattr(module, 'SLUG') and hasattr(module, 'run'):
                   if is_disabled(module.SLUG):
                       logger.warning(f"Plugin {disabled_message(module.SLUG)}")
                       continue
                   if module.SLUG in plugin_approaches:
                       logger.info(f"Overriding {source} plugin: {module.SLUG}")
                   plugin_approaches[module.SLUG] = module.run
                   logger.info(f"Loaded {source} plugin: {module.SLUG}")
               else:
                   logger.warning(f"Plugin {module_name} from {source} missing required attributes (SLUG and run)")
           except Exception as e:
               logger.error(f"Error loading {source} plugin {plugin_file}: {str(e)}")

   if not plugin_approaches:
       logger.warning("No plugins loaded from any location")

def get_config_path():
    # Get installed package config directory
    import optillm
    package_config_dir = os.path.join(os.path.dirname(optillm.__file__), 'cepo', 'configs')
    package_config_path = os.path.join(package_config_dir, 'cepo_config.yaml')

    # Get local project config directory
    current_dir = os.getcwd() if server_config.get("config_dir", "") == "" else server_config["config_dir"]
    local_config_dir = os.path.join(current_dir, 'optillm', 'cepo', 'configs')
    local_config_path = os.path.join(local_config_dir, 'cepo_config.yaml')

    # If local config exists and is different from package config, use local
    if os.path.exists(local_config_path) and local_config_path != package_config_path:
        logger.debug(f"Using local config from: {local_config_path}")
        return local_config_path

    # Otherwise use package config
    logger.debug(f"Using package config from: {package_config_path}")
    return package_config_path

def parse_combined_approach(model: str, known_approaches: list, plugin_approaches: dict):
    if model == 'auto':
        return 'SINGLE', ['none'], model

    parts = model.split('-')
    approaches = []
    operation = 'SINGLE'
    model_parts = []
    parsing_approaches = True

    for part in parts:
        if parsing_approaches:
            if part in known_approaches or part in plugin_approaches:
                approaches.append(part)
            elif '&' in part:
                operation = 'AND'
                approaches.extend(part.split('&'))
            elif '|' in part:
                operation = 'OR'
                approaches.extend(part.split('|'))
            else:
                parsing_approaches = False
                model_parts.append(part)
        else:
            model_parts.append(part)

    if not approaches:
        approaches = ['none']
        operation = 'SINGLE'

    actual_model = '-'.join(model_parts)

    return operation, approaches, actual_model

def execute_single_approach(approach, system_prompt, initial_query, client, model, request_config: dict = None, request_id: str = None, messages: list = None):
    if is_disabled(approach):
        raise ValueError(disabled_message(approach))

    if approach in known_approaches:
        if approach == 'none':
            # Use the request_config that was already prepared and passed to this function
            kwargs = request_config.copy() if request_config else {}

            # Remove items that are handled separately by the framework
            # Note: 'n' is NOT removed - the none_approach passes it to the client which handles multiple completions
            kwargs.pop('stream', None)  # stream is handled by proxy()
            kwargs.pop('optillm_approach', None)

            # _execute_completion copies max_completion_tokens to max_tokens for approaches;
            # don't forward the copy, since o-series and gpt-5 models reject max_tokens.
            if kwargs.get('max_completion_tokens') is not None:
                kwargs.pop('max_tokens', None)

            # Pass the original messages through when available so multi-turn
            # structure, tool_calls and tool results reach the provider intact.
            # Otherwise reconstruct them from system_prompt and initial_query.
            if not messages:
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                if initial_query:
                    messages.append({"role": "user", "content": initial_query})

            logger.debug(f"none_approach parameters: {sorted(kwargs)}")
            response = none_approach(original_messages=messages, client=client, model=model, request_id=request_id, **kwargs)
            # For none approach, we return the response and a token count of 0
            # since the full token count is already in the response
            return response, 0
        elif approach == 'mcts':
            # Read the MCTS params from the per-request config (falling back to
            # the server defaults) instead of the shared global server_config.
            # Reading them off the global races with concurrent requests that
            # overwrite it between the write in proxy() and this read (issue #304).
            mcts_config = request_config or {}
            return chat_with_mcts(system_prompt, initial_query, client, model,
                                            mcts_config.get('mcts_simulations', server_config['mcts_simulations']),
                                            mcts_config.get('mcts_exploration', server_config['mcts_exploration']),
                                            mcts_config.get('mcts_depth', server_config['mcts_depth']), request_config, request_id)
        elif approach == 'bon':
            return  best_of_n_sampling(system_prompt, initial_query, client, model, server_config['best_of_n'], request_config, request_id)
        elif approach == 'moa':
            return mixture_of_agents(system_prompt, initial_query, client, model, request_config, request_id)
        elif approach == 'rto':
            return round_trip_optimization(system_prompt, initial_query, client, model, request_config, request_id)
        elif approach == 'z3':
            z3_solver = Z3SymPySolverSystem(system_prompt, client, model, request_config=request_config, request_id=request_id)
            return z3_solver.process_query(initial_query)
        elif approach == "self_consistency":
            return advanced_self_consistency_approach(system_prompt, initial_query, client, model, request_config, request_id)
        elif approach == "pvg":
            return inference_time_pv_game(system_prompt, initial_query, client, model, request_config=request_config, request_id=request_id)
        elif approach == "rstar":
            rstar = RStar(system_prompt, client, model,
                          max_depth=server_config['rstar_max_depth'], num_rollouts=server_config['rstar_num_rollouts'],
                          c=server_config['rstar_c'], request_config=request_config, request_id=request_id)
            return rstar.solve(initial_query)
        elif approach == "cot_reflection":
            return cot_reflection(system_prompt, initial_query, client, model, return_full_response=server_config['return_full_response'], request_config=request_config, request_id=request_id)
        elif approach == 'plansearch':
            return plansearch(system_prompt, initial_query, client, model, n=server_config['n'], request_config=request_config, request_id=request_id)
        elif approach == 'leap':
            return leap(system_prompt, initial_query, client, model, request_config, request_id)
        elif approach == 're2':
            return re2_approach(system_prompt, initial_query, client, model, n=server_config['n'], request_config=request_config, request_id=request_id)
        elif approach == 'cepo':
            return cepo(system_prompt, initial_query, client, model, cepo_config, request_id)
        elif approach == 'mars':
            return multi_agent_reasoning_system(system_prompt, initial_query, client, model, request_config=request_config, request_id=request_id)
    elif approach in plugin_approaches:
        # Check if the plugin accepts request_config
        plugin_func = plugin_approaches[approach]
        import inspect
        sig = inspect.signature(plugin_func)

        # Check if the plugin function is async
        is_async = inspect.iscoroutinefunction(plugin_func)

        if is_async:
            # For async functions, we need to run them in an event loop
            import asyncio
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                if 'request_config' in sig.parameters:
                    # Plugin supports request_config
                    result = loop.run_until_complete(plugin_func(system_prompt, initial_query, client, model, request_config=request_config))
                else:
                    # Legacy plugin without request_config support
                    result = loop.run_until_complete(plugin_func(system_prompt, initial_query, client, model))
                return result
            finally:
                loop.close()
        else:
            # For synchronous functions, call directly
            plugin_kwargs = {}
            if 'messages' in sig.parameters:
                # Plugin wants the original request messages (e.g. proxy passthrough)
                plugin_kwargs['messages'] = messages
            if 'request_config' in sig.parameters:
                # Plugin supports request_config
                return plugin_func(system_prompt, initial_query, client, model, request_config=request_config, **plugin_kwargs)
            else:
                # Legacy plugin without request_config support
                return plugin_func(system_prompt, initial_query, client, model)
    else:
        raise ValueError(f"Unknown approach: {approach}")

def execute_combined_approaches(approaches, system_prompt, initial_query, client, model, request_config: dict = None):
    final_response = initial_query
    total_tokens = 0
    for approach in approaches:
        response, tokens = execute_single_approach(approach, system_prompt, final_response, client, model, request_config)
        final_response = response
        total_tokens += tokens
    return final_response, total_tokens

async def execute_parallel_approaches(approaches, system_prompt, initial_query, client, model, request_config: dict = None):
    async def run_approach(approach):
        return await asyncio.to_thread(execute_single_approach, approach, system_prompt, initial_query, client, model, request_config)

    tasks = [run_approach(approach) for approach in approaches]
    results = await asyncio.gather(*tasks)
    responses, tokens = zip(*results)
    return list(responses), sum(tokens)

def execute_n_times(n: int, approaches, operation: str, system_prompt: str, initial_query: str, client: Any, model: str,
                     request_config: dict = None, request_id: str = None, messages: list = None) -> Tuple[Union[str, List[str]], int]:
    """
    Execute the pipeline n times and return n responses.

    Args:
        n (int): Number of times to run the pipeline
        approaches (list): List of approaches to execute
        operation (str): Operation type ('SINGLE', 'AND', or 'OR')
        system_prompt (str): System prompt
        initial_query (str): Initial query
        client: OpenAI client instance
        model (str): Model identifier

    Returns:
        Tuple[Union[str, List[str]], int]: List of responses and total token count
    """
    responses = []
    total_tokens = 0

    for _ in range(n):
        if operation == 'SINGLE':
            response, tokens = execute_single_approach(approaches[0], system_prompt, initial_query, client, model, request_config, request_id, messages)
        elif operation == 'AND':
            response, tokens = execute_combined_approaches(approaches, system_prompt, initial_query, client, model, request_config)
        elif operation == 'OR':
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            response, tokens = loop.run_until_complete(execute_parallel_approaches(approaches, system_prompt, initial_query, client, model, request_config))
            loop.close()
        else:
            raise ValueError(f"Unknown operation: {operation}")

        # If response is already a list (from OR operation), extend responses
        # Otherwise append the single response
        if isinstance(response, list):
            responses.extend(response)
        else:
            responses.append(response)
        total_tokens += tokens

    # If n=1 and we got a single response, return it as is
    # Otherwise return the list of responses
    if n == 1 and len(responses) == 1:
        return responses[0], total_tokens
    return responses, total_tokens

def generate_streaming_response(final_response, model, usage=None):
    # Generate a unique response ID
    response_id = f"chatcmpl-{int(time.time()*1000)}"
    created = int(time.time())

    # Yield the final response with OpenAI-compatible format
    if isinstance(final_response, list):
        for index, response in enumerate(final_response):
            # First chunk includes role
            yield "data: " + json.dumps({
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"delta": {"role": "assistant", "content": response}, "index": index, "finish_reason": "stop"}],
            }) + "\n\n"
    else:
        # First chunk includes role
        yield "data: " + json.dumps({
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"delta": {"role": "assistant", "content": final_response}, "index": 0, "finish_reason": "stop"}],
        }) + "\n\n"

    if usage:
        yield "data: " + json.dumps({
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "usage": usage,
        }) + "\n\n"

    # Yield the final message to indicate the stream has ended
    yield "data: [DONE]\n\n"

def generate_streaming_completion(completion, model, include_usage=False):
    """
    Convert a full (non-streamed) chat completion dict into SSE chunks.

    Unlike generate_streaming_response, this keeps tool_calls, reasoning
    content, finish_reason and usage so agent clients (Crush, Cline, etc.)
    get the same information they would from a streamed provider response.
    """
    response_id = completion.get('id') or f"chatcmpl-{int(time.time()*1000)}"
    created = completion.get('created') or int(time.time())
    model = completion.get('model') or model

    def chunk(choices, **extra):
        return "data: " + json.dumps({
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": choices,
            **extra,
        }) + "\n\n"

    for choice in completion.get('choices') or []:
        message = choice.get('message') or {}
        delta = {"role": message.get('role') or "assistant"}
        for key in ('content', 'reasoning_content', 'refusal'):
            if message.get(key) is not None:
                delta[key] = message[key]
        if message.get('tool_calls'):
            # Streamed tool call deltas must carry their position in the list
            delta['tool_calls'] = [{"index": i, **tool_call} for i, tool_call in enumerate(message['tool_calls'])]
        content_choice = {"index": choice.get('index', 0), "delta": delta, "finish_reason": None}
        # The built-in server returns logprobs on the message
        logprobs = choice.get('logprobs') or message.get('logprobs')
        if logprobs:
            content_choice['logprobs'] = logprobs
        yield chunk([content_choice])
        yield chunk([{"index": choice.get('index', 0), "delta": {}, "finish_reason": choice.get('finish_reason') or "stop"}])

    if include_usage and completion.get('usage'):
        yield chunk([], usage=completion['usage'])

    yield "data: [DONE]\n\n"

def parse_conversation(messages):
    system_parts = []
    conversation = []
    optillm_approach = None

    for message in messages:
        role = message.get('role')
        # Assistant messages carrying tool_calls have content None
        content = message.get('content') or ''

        # Handle content that could be a list or string
        if isinstance(content, list):
            # Extract text content from the list
            text_content = ' '.join(
                item.get('text', '') for item in content
                if isinstance(item, dict) and item.get('type') == 'text'
            )
        else:
            text_content = content

        if role == 'assistant' and not text_content:
            continue

        if role == 'system':
            text_content, system_approach = extract_optillm_approach(text_content)
            optillm_approach = system_approach or optillm_approach
            system_parts.append(text_content)
        elif role == 'user':
            if not optillm_approach:
                text_content, optillm_approach = extract_optillm_approach(text_content)
            conversation.append(f"User: {text_content}")
        elif role == 'assistant':
            conversation.append(f"Assistant: {text_content}")

    # Approaches take a single system prompt
    system_prompt = "\n\n".join(part for part in system_parts if part)
    initial_query = "\n".join(conversation)
    return system_prompt, initial_query, optillm_approach

def tagged_conversation_to_messages(response_text):
    """Convert a tagged conversation string or list of strings into a list of messages.
    If the input doesn't begin with a User:/Assistant: tag, return it as is, so
    that answers which merely mention those words are not cut.

    Args:
        response_text: Either a string containing "User:" and "Assistant:" tags,
                      or a list of such strings.

    Returns:
        If input begins with a tag: A list of message dictionaries.
        Otherwise: The original input.
    """
    def process_single_response(text):
        if not text.strip().startswith(("User:", "Assistant:")):
            return text

        messages = []
        # Split on tags at the start of a line, keeping the delimiter
        parts = re.split(r'(?m)(?=^(User:|Assistant:))', text.strip())
        # Remove empty strings
        parts = [p for p in parts if p.strip()]

        for part in parts:
            part = part.strip()
            if part.startswith('User:'):
                messages.append({
                    'role': 'user',
                    'content': part[5:].strip()
                })
            elif part.startswith('Assistant:'):
                messages.append({
                    'role': 'assistant',
                    'content': part[10:].strip()
                })
        return messages

    if isinstance(response_text, list):
        processed = [process_single_response(text) for text in response_text]
        # If none of the responses had tags, return original list
        if all(isinstance(p, str) for p in processed):
            return response_text
        return processed
    else:
        return process_single_response(response_text or "")

def extract_optillm_approach(content):
    match = re.search(r'<optillm_approach>(.*?)</optillm_approach>', content)
    if match:
        approach = match.group(1)
        content = re.sub(r'<optillm_approach>.*?</optillm_approach>', '', content).strip()
        return content, approach
    return content, None

def strip_optillm_approach_tags(messages):
    """
    Return a copy of the request messages with <optillm_approach> tags removed,
    keeping roles, tool_calls and tool results intact for passthrough.
    """
    stripped = []
    for message in messages:
        message = dict(message)
        content = message.get('content')
        if isinstance(content, str):
            message['content'], _ = extract_optillm_approach(content)
        elif isinstance(content, list):
            message['content'] = [
                {**item, 'text': extract_optillm_approach(item['text'])[0]}
                if isinstance(item, dict) and isinstance(item.get('text'), str) else item
                for item in content
            ]
        stripped.append(message)
    return stripped

# Optional API key configuration to secure the proxy
@app.before_request
def check_api_key():
    if server_config['optillm_api_key']:
        if request.path == "/health":
            return

        def unauthorized(message):
            if request.path.startswith('/v1/messages'):
                return jsonify(anthropic_api.error_body(message, 401)), 401
            return jsonify({"error": message}), 401

        auth_header = request.headers.get('Authorization')
        if auth_header and auth_header.startswith('Bearer '):
            client_key = auth_header.split('Bearer ', 1)[1].strip()
        elif request.path.startswith('/v1/messages') and request.headers.get('x-api-key'):
            client_key = request.headers['x-api-key'].strip()
        else:
            return unauthorized("Invalid Authorization header. Expected format: 'Authorization: Bearer YOUR_API_KEY'")

        if not secrets.compare_digest(client_key.encode(), server_config['optillm_api_key'].encode()):
            return unauthorized("Invalid API key")

class CompletionError(Exception):
    """Raised by the shared completion pipeline on processing failure.
    Endpoints map it to a JSON response with the given HTTP status."""

    def __init__(self, message: str, status_code: int = 500):
        super().__init__(message)
        self.status_code = status_code


class CompletionOutcome:
    """Result of the shared completion pipeline (see _execute_completion).

    response: str, list[str], or a full OpenAI-shaped completion dict passed
              through from the 'none' approach / a full-response plugin
              (e.g. proxy) / batch mode
    completion_tokens: usage count reported by the approach
    model: dispatch model name (approach-prefixed)
    prompt_tokens: prompt tokens of all provider calls made for the request
    passthrough: None on the normal path, 'dict' when response is a
                 passthrough completion dict, 'batch' for batch mode
    request_id: conversation logging id (or None)
    """
    __slots__ = ('response', 'completion_tokens', 'model', 'passthrough', 'request_id', 'prompt_tokens')

    def __init__(self, response, completion_tokens, model, passthrough, request_id, prompt_tokens=0):
        self.response = response
        self.completion_tokens = completion_tokens
        self.model = model
        self.passthrough = passthrough
        self.request_id = request_id
        self.prompt_tokens = prompt_tokens


def _count_prompt_tokens(client, system_prompt: str, initial_query: str) -> int:
    """Prompt tokens used by all provider calls of a request.

    Plugins that bring their own client (e.g. proxy) are not counted by
    ProviderClient; estimate those from the prompt at 4 characters per token.
    """
    return client.prompt_tokens or max(1, len(f"{system_prompt}{initial_query}") // 4)


def _build_usage(prompt_tokens: int, completion_tokens: int, texts) -> dict:
    return {
        'prompt_tokens': prompt_tokens,
        'completion_tokens': completion_tokens,
        'total_tokens': prompt_tokens + completion_tokens,
        'completion_tokens_details': {
            'reasoning_tokens': sum(count_reasoning_tokens(text) for text in texts if isinstance(text, str))
        }
    }


def _normalize_response_texts(response):
    """Convert tagged conversation output to plain text(s)."""
    if isinstance(response, list):
        processed_response = tagged_conversation_to_messages(response)
        # If processed_response is a list of message lists, extract last message content
        if processed_response != response:  # Only process if format changed
            response = [msg[-1]['content'] if isinstance(msg, list) and msg else msg
                    for msg in processed_response]
        # Otherwise keep original response
    else:
        messages = tagged_conversation_to_messages(response)
        if isinstance(messages, list) and messages:  # Only process if format changed
            response = messages[-1]['content']
    return response


def _execute_completion(data: dict, messages: list, bearer_token: str) -> CompletionOutcome:
    """
    Shared completion pipeline behind /v1/chat/completions and /v1/completions.

    Parses request_config, resolves the approach/model pair, builds the client
    and dispatches to the selected approach(es). Request parsing (auth header,
    prompt/messages extraction) and response shaping stay in the endpoints so
    each can keep its own protocol shape.

    Raises CompletionError on processing failure; endpoints map that to a JSON
    error response.
    """
    # Log field names only: values can hold credentials and private prompts
    logger.debug(f'Request fields: {sorted(data)}, messages: {len(messages)}')

    rejected_fields = OPERATOR_ONLY_REQUEST_FIELDS.intersection(data)
    if rejected_fields:
        raise CompletionError(
            f"Fields not allowed in a request: {', '.join(sorted(rejected_fields))}. "
            "Provider endpoints and credentials are configured on the server.", 400)

    stream = data.get('stream', False)
    model = data.get('model', server_config['model'])
    n = data.get('n', server_config['n'])  # Get n value from request or config
    # Extract response_format if present
    response_format = data.get("response_format", None)

    # Handle max_completion_tokens (preferred) and max_tokens (deprecated but supported)
    # Priority: max_completion_tokens > max_tokens
    max_completion_tokens = data.get('max_completion_tokens')
    max_tokens = data.get('max_tokens')

    # Explicit keys that we are already handling
    explicit_keys = {'stream', 'stream_options', 'messages', 'model', 'n', 'response_format', 'max_completion_tokens', 'max_tokens'}

    # Copy the rest into request_config
    request_config = {k: v for k, v in data.items() if k not in explicit_keys}

    # Add the explicitly handled ones
    request_config.update({
        "stream": stream,
        "n": n,
    })

    # Only add response_format if it's not None
    if response_format is not None:
        request_config['response_format'] = response_format

    # Add token limits to request_config with proper priority
    if max_completion_tokens is not None:
        request_config['max_completion_tokens'] = max_completion_tokens
        request_config['max_tokens'] = max_completion_tokens  # For backward compatibility with approaches that read max_tokens
    elif max_tokens is not None:
        request_config['max_tokens'] = max_tokens

    optillm_approach = data.get('optillm_approach', server_config['approach'])
    # MCTS params are resolved per-request in execute_single_approach: any
    # client-sent mcts_* values are already in request_config (copied from the
    # request body above) and the server defaults are used as the fallback there.
    # We deliberately do NOT write them back into the shared global server_config:
    # concurrent requests would overwrite each other's values between the write
    # here and the read in execute_single_approach, silently corrupting results
    # under any threaded WSGI server (and the write also leaked one request's
    # params into every later request). See issue #304.

    system_prompt, initial_query, message_optillm_approach = parse_conversation(messages)
    passthrough_messages = strip_optillm_approach_tags(messages)

    if message_optillm_approach:
        optillm_approach = message_optillm_approach

    if optillm_approach != "auto":
        model = f"{optillm_approach}-{model}"

    base_url = server_config['base_url']
    default_client, api_key = get_config()

    # Include the code-executing slugs so that a disabled one is reported clearly
    # instead of being mistaken for part of the model name
    operation, approaches, model = parse_combined_approach(
        model, known_approaches, {**plugin_approaches, **dict.fromkeys(CODE_EXECUTION_SLUGS)})
    for slug in [*approaches, *(request_config.get(field) for field in PROXY_WRAP_FIELDS)]:
        if is_disabled(slug):
            raise CompletionError(disabled_message(slug), 403)

    # Start conversation logging if enabled
    request_id = None
    if conversation_logger and conversation_logger.enabled:
        request_id = conversation_logger.start_conversation(
            client_request={
                'messages': messages,
                'model': data.get('model', server_config['model']),
                'stream': stream,
                'n': n,
                **{k: v for k, v in data.items() if k not in {'messages', 'model', 'stream', 'n'}}
            },
            approach=approaches[0] if len(approaches) == 1 else f"{operation}({','.join(approaches)})",
            model=model
        )

    # Log approach and request start with ID for terminal monitoring
    request_id_str = f' [Request: {request_id}]' if request_id else ''
    logger.info(f'Using approach(es) {approaches}, operation {operation}, with model {model}{request_id_str}')
    if request_id:
        logger.info(f'Request {request_id}: Starting processing')

    if bearer_token != "" and bearer_token.startswith("sk-"):
        api_key = bearer_token
        if base_url != "":
            client = OpenAI(api_key=api_key, base_url=base_url, max_retries=server_config.get('max_retries', 2))
        else:
            client = OpenAI(api_key=api_key, max_retries=server_config.get('max_retries', 2))
    else:
        client = default_client
    client = ProviderClient(client)

    try:
        # Route to batch processing if batch mode is enabled
        if request_batcher is not None:
            try:
                # Create request data for batching
                batch_request_data = {
                    'system_prompt': system_prompt,
                    'initial_query': initial_query,
                    'messages': passthrough_messages,
                    'client': client,
                    'model': model,
                    'request_config': request_config,
                    'approaches': approaches,
                    'operation': operation,
                    'n': n,
                    'stream': stream,
                    'optillm_approach': optillm_approach
                }

                logger.debug("Routing request to batch processor")
                result = request_batcher.add_request(batch_request_data)
                return CompletionOutcome(result, 0, model, 'batch', request_id)

            except BatchingError as e:
                logger.error(f"Batch processing failed: {e}")
                raise CompletionError(str(e))

        # Check if any of the approaches is 'none'
        contains_none = any(approach == 'none' for approach in approaches)

        if operation == 'SINGLE' and approaches[0] == 'none':
            # Pass through the request including the n parameter
            result, completion_tokens = execute_single_approach(approaches[0], system_prompt, initial_query, client, model, request_config, request_id, passthrough_messages)

            # Log the final response and finalize conversation logging
            if conversation_logger and request_id:
                conversation_logger.log_final_response(request_id, result)
                conversation_logger.finalize_conversation(request_id)

            return CompletionOutcome(result, completion_tokens, model, 'dict', request_id)

        elif operation == 'AND' or operation == 'OR':
            if contains_none:
                raise ValueError("'none' approach cannot be combined with other approaches")

        # Handle non-none approaches with n attempts
        response, completion_tokens = execute_n_times(n, approaches, operation, system_prompt, initial_query, client, model, request_config, request_id, passthrough_messages)

        # Check if the response is a full dict (like from proxy plugin or none approach)
        if operation == 'SINGLE' and isinstance(response, dict) and 'choices' in response and 'usage' in response:
            # This is a full response dict, return it directly
            if conversation_logger and request_id:
                conversation_logger.log_final_response(request_id, response)
                conversation_logger.finalize_conversation(request_id)

            return CompletionOutcome(response, completion_tokens, model, 'dict', request_id)

    except CompletionError:
        raise
    except Exception as e:
        # Log error to conversation logger if enabled
        if conversation_logger and request_id:
            conversation_logger.log_error(request_id, str(e))
            conversation_logger.finalize_conversation(request_id)

        request_id_str = f' {request_id}' if request_id else ''
        logger.error(f"Error processing request{request_id_str}: {str(e)}")
        if logger.getEffectiveLevel() == logging.DEBUG:
            logger.exception("Debug request exception")
        raise CompletionError(str(e), 403 if isinstance(e, CodeExecutionDisabledError) else 500)

    return CompletionOutcome(response, completion_tokens, model, None, request_id,
                             _count_prompt_tokens(client, system_prompt, initial_query))


@app.route('/v1/chat/completions', methods=['POST'])
def proxy():
    logger.info('Received request to /v1/chat/completions')
    data = request.get_json()
    auth_header = request.headers.get("Authorization")
    bearer_token = ""

    if auth_header and auth_header.startswith("Bearer "):
        bearer_token = auth_header.split("Bearer ")[1].strip()

    messages = data.get('messages', [])
    stream = data.get('stream', False)

    try:
        outcome = _execute_completion(data, messages, bearer_token)
    except CompletionError as e:
        return jsonify({"error": str(e)}), e.status_code

    # Batch mode returns the aggregated response as-is (no streaming wrapper,
    # matching the historical behavior of the batch path)
    if outcome.passthrough == 'batch':
        return jsonify(outcome.response), 200

    # stream_options only applies to our own SSE output; upstream calls are
    # never streamed and providers reject stream_options without stream=true
    include_usage = bool((data.get('stream_options') or {}).get('include_usage'))

    if stream:
        if isinstance(outcome.response, dict):
            # Full completion dict from the 'none' approach or a full-response plugin
            if outcome.request_id:
                logger.info(f'Request {outcome.request_id}: Completed (streaming response)')
            return Response(generate_streaming_completion(outcome.response, outcome.model, include_usage), content_type='text/event-stream')
        response = _normalize_response_texts(outcome.response)
        usage = _build_usage(outcome.prompt_tokens, outcome.completion_tokens,
                             response if isinstance(response, list) else [response]) if include_usage else None
        return Response(generate_streaming_response(response, outcome.model, usage), content_type='text/event-stream')

    if isinstance(outcome.response, dict):
        # Full completion dict: return it directly
        if outcome.request_id:
            logger.info(f'Request {outcome.request_id}: Completed')
        return jsonify(outcome.response), 200

    response = _normalize_response_texts(outcome.response)

    response_data = {
        'model': outcome.model,
        'choices': [],
        'usage': _build_usage(outcome.prompt_tokens, outcome.completion_tokens,
                              response if isinstance(response, list) else [response])
    }

    if isinstance(response, list):
        for index, resp in enumerate(response):
            response_data['choices'].append({
                'index': index,
                'message': {
                    'role': 'assistant',
                    'content': resp,
                },
                'finish_reason': 'stop'
            })
    else:
        response_data['choices'].append({
            'index': 0,
            'message': {
                'role': 'assistant',
                'content': response,
            },
            'finish_reason': 'stop'
        })

    # Log the final response and finalize conversation logging
    if conversation_logger and outcome.request_id:
        conversation_logger.log_final_response(outcome.request_id, response_data)
        conversation_logger.finalize_conversation(outcome.request_id)

    logger.debug('Returning API response')
    if outcome.request_id:
        logger.info(f'Request {outcome.request_id}: Completed')
    return jsonify(response_data), 200

@app.route('/v1/completions', methods=['POST'])
def completions():
    """
    Legacy text completions endpoint, complementing /v1/chat/completions so
    the built-in inference server also serves OpenAI-legacy clients
    (issue #170). Reuses the shared completion pipeline; streaming is not
    supported in this first version.
    """
    logger.info('Received request to /v1/completions')
    data = request.get_json()
    if data is None:
        return jsonify({"error": "Request body must be JSON"}), 400

    auth_header = request.headers.get("Authorization")
    bearer_token = ""

    if auth_header and auth_header.startswith("Bearer "):
        bearer_token = auth_header.split("Bearer ")[1].strip()

    if data.get('stream', False):
        return jsonify({"error": "stream=true is not supported on /v1/completions yet; use /v1/chat/completions for streaming"}), 400

    prompt = data.get('prompt')
    if prompt is None:
        return jsonify({"error": "'prompt' is required for /v1/completions"}), 400

    prompts = prompt if isinstance(prompt, list) else [prompt]
    if not prompts or not all(isinstance(p, str) for p in prompts):
        return jsonify({"error": "'prompt' must be a string or a list of strings"}), 400

    # Map each prompt to a single user message and run the shared pipeline
    # once per prompt (no HTTP self-call). 'prompt' itself is not a chat API
    # parameter, so it is dropped before dispatch.
    outcomes = []
    try:
        for single_prompt in prompts:
            request_data = {k: v for k, v in data.items() if k != 'prompt'}
            request_data['messages'] = [{"role": "user", "content": single_prompt}]
            outcomes.append(_execute_completion(request_data, request_data['messages'], bearer_token))
    except CompletionError as e:
        return jsonify({"error": str(e)}), e.status_code

    choices = []
    completion_tokens_total = 0
    prompt_tokens_total = 0
    passthrough_usage = None
    model = outcomes[-1].model

    for outcome in outcomes:
        if outcome.passthrough is not None:
            # Full completion dict (batch mode / 'none' approach / full-response
            # plugin): map chat choices to legacy text choices
            for choice in outcome.response.get('choices', []):
                message = choice.get('message') or {}
                choices.append({
                    'index': len(choices),
                    'text': message.get('content', ''),
                    'logprobs': choice.get('logprobs'),
                    'finish_reason': choice.get('finish_reason', 'stop'),
                })
            if outcome.response.get('usage'):
                passthrough_usage = outcome.response['usage']
            continue

        response = _normalize_response_texts(outcome.response)
        texts = response if isinstance(response, list) else [response]
        completion_tokens_total += outcome.completion_tokens
        prompt_tokens_total += outcome.prompt_tokens
        for text in texts:
            choices.append({
                'index': len(choices),
                'text': text,
                'logprobs': None,
                'finish_reason': 'stop',
            })

    response_data = {
        'id': f"cmpl-{uuid.uuid4().hex}",
        'object': 'text_completion',
        'created': int(time.time()),
        'model': model,
        'choices': choices,
        'usage': passthrough_usage if passthrough_usage is not None else _build_usage(
            prompt_tokens_total, completion_tokens_total, [choice['text'] for choice in choices])
    }

    # Log the final response and finalize conversation logging for the normal
    # path (passthrough paths are logged and finalized inside the pipeline)
    for outcome in outcomes:
        if conversation_logger and outcome.request_id and outcome.passthrough is None:
            conversation_logger.log_final_response(outcome.request_id, response_data)
            conversation_logger.finalize_conversation(outcome.request_id)

    logger.debug('Returning API response')
    for outcome in outcomes:
        if outcome.request_id:
            logger.info(f'Request {outcome.request_id}: Completed')
    return jsonify(response_data), 200

@app.route('/v1/messages', methods=['POST'])
def anthropic_messages():
    """Anthropic Messages API, for clients such as Claude Code (issue #308)."""
    logger.info('Received request to /v1/messages')
    data = request.get_json(silent=True)
    try:
        chat_request = anthropic_api.to_chat_request(data)
        if not isinstance(data.get('max_tokens'), int):
            raise anthropic_api.InvalidRequestError('max_tokens is required')
        # The client's Anthropic key is never forwarded: the provider and its
        # credentials are configured on the server
        outcome = _execute_completion(chat_request, chat_request['messages'], "")
    except anthropic_api.InvalidRequestError as e:
        return jsonify(anthropic_api.error_body(str(e), 400)), 400
    except CompletionError as e:
        return jsonify(anthropic_api.error_body(str(e), e.status_code)), e.status_code

    response = outcome.response
    if not isinstance(response, dict):
        response = _normalize_response_texts(response)
    message = anthropic_api.to_message(response, data['model'], {
        'prompt_tokens': outcome.prompt_tokens, 'completion_tokens': outcome.completion_tokens})

    # Passthrough responses are logged and finalized inside the pipeline
    if conversation_logger and outcome.request_id and outcome.passthrough is None:
        conversation_logger.log_final_response(outcome.request_id, message)
        conversation_logger.finalize_conversation(outcome.request_id)

    if data.get('stream'):
        return Response(anthropic_api.stream_message(message), content_type='text/event-stream')
    return jsonify(message), 200

@app.route('/v1/messages/count_tokens', methods=['POST'])
def anthropic_count_tokens():
    """Estimate the input tokens of a Messages API request."""
    try:
        chat_request = anthropic_api.to_chat_request(request.get_json(silent=True))
    except anthropic_api.InvalidRequestError as e:
        return jsonify(anthropic_api.error_body(str(e), 400)), 400
    return jsonify({'input_tokens': anthropic_api.estimate_tokens(chat_request)}), 200

@app.route('/v1/models', methods=['GET'])
def proxy_models():
    logger.info('Received request to /v1/models')
    default_client, API_KEY = get_config()
    try:
        proxy_models_data = None
        if server_config['approach'] == 'proxy':
            # List models from the proxy plugin's providers, not --base-url
            from optillm.plugins.proxy.config import ProxyConfig
            from optillm.plugins.proxy.client import list_provider_models
            proxy_config = ProxyConfig.load()
            if proxy_config.get('providers'):
                proxy_models_data = {"object": "list", "data": list_provider_models(proxy_config)}

        if proxy_models_data is not None:
            models_data = proxy_models_data
        elif server_config['base_url']:
            client = OpenAI(api_key=API_KEY, base_url=server_config['base_url'])
            # For external API, fetch models using the OpenAI client
            models_response = client.models.list()
            # Convert to dict format
            models_data = {
                "object": "list",
                "data": [model.dict() for model in models_response.data]
            }
        else:
            # For local inference, create a models response manually
            current_model = server_config.get('model', 'gpt-3.5-turbo')
            models_data = {
                "object": "list",
                "data": [
                    {
                        "id": current_model,
                        "object": "model",
                        "created": 1677610602,
                        "owned_by": "optillm"
                    }
                ]
            }

        logger.debug('Models retrieved successfully')
        return jsonify(models_data), 200
    except Exception as e:
        logger.error(f"Error fetching models: {str(e)}")
        return jsonify({"error": f"Error fetching models: {str(e)}"}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"}), 200

def parse_args():
    parser = argparse.ArgumentParser(description="Run LLM inference with various approaches.")

    try:
        from optillm import __version__ as package_version
    except ImportError:
        package_version = "unknown"

    parser.add_argument('--version', action='version',
                       version=f'%(prog)s {package_version}',
                       help="Show program's version number and exit")

    # Define arguments and their corresponding environment variables
    args_env = [
        ("--optillm-api-key", "OPTILLM_API_KEY", str, "", "Optional API key for client authentication to optillm"),
        ("--approach", "OPTILLM_APPROACH", str, "auto", "Inference approach to use", sorted({*known_approaches, *plugin_approaches, *CODE_EXECUTION_SLUGS})),
        ("--mcts-simulations", "OPTILLM_SIMULATIONS", int, 2, "Number of MCTS simulations"),
        ("--mcts-exploration", "OPTILLM_EXPLORATION", float, 0.2, "Exploration weight for MCTS"),
        ("--mcts-depth", "OPTILLM_DEPTH", int, 1, "Simulation depth for MCTS"),
        ("--model", "OPTILLM_MODEL", str, "gpt-4o-mini", "OpenAI model to use"),
        ("--rstar-max-depth", "OPTILLM_RSTAR_MAX_DEPTH", int, 3, "Maximum depth for rStar algorithm"),
        ("--rstar-num-rollouts", "OPTILLM_RSTAR_NUM_ROLLOUTS", int, 5, "Number of rollouts for rStar algorithm"),
        ("--rstar-c", "OPTILLM_RSTAR_C", float, 1.4, "Exploration constant for rStar algorithm"),
        ("--n", "OPTILLM_N", int, 1, "Number of final responses to be returned"),
        ("--return-full-response", "OPTILLM_RETURN_FULL_RESPONSE", bool, False, "Return the full response including the CoT with <thinking> tags"),
        ("--max-retries", "OPTILLM_MAX_RETRIES", int, 2, "Times to retry a provider call that is throttled or fails temporarily"),
        ("--max-concurrent-calls", "OPTILLM_MAX_CONCURRENT_CALLS", int, 0, "Maximum provider calls in flight at once, to stay under a rate limit (0 for no limit)"),
        ("--host", "OPTILLM_HOST", str, "127.0.0.1", "Host address to bind the server to (use 0.0.0.0 to allow external connections)"),
        ("--port", "OPTILLM_PORT", int, 8000, "Specify the port to run the proxy"),
        ("--log", "OPTILLM_LOG", str.lower, "info", "Specify the logging level", list(logging_levels.keys())),
        ("--launch-gui", "OPTILLM_LAUNCH_GUI", bool, False, "Launch a Gradio chat interface"),
        ("--plugins-dir", "OPTILLM_PLUGINS_DIR", str, "", "Path to the plugins directory"),
        ("--log-conversations", "OPTILLM_LOG_CONVERSATIONS", bool, False, "Enable conversation logging with full metadata"),
        ("--conversation-log-dir", "OPTILLM_CONVERSATION_LOG_DIR", str, str(Path.home() / ".optillm" / "conversations"), "Directory to save conversation logs"),
        ("--readurls-allow-internal", "OPTILLM_READURLS_ALLOW_INTERNAL", bool, False, "Allow the readurls plugin to fetch non-public/internal URLs (disables SSRF protection)"),
        ("--enable-unsafe-plugins", "OPTILLM_ENABLE_UNSAFE_PLUGINS", str, "", "Comma-separated slugs of code-executing approaches and plugins to enable (executecode, coc, z3); these are disabled by default"),
        ("--trust-remote-code-models", "OPTILLM_TRUST_REMOTE_CODE_MODELS", str, "", "Comma-separated local models, besides --model, that may run the custom code they ship"),
    ]

    for arg, env, type_, default, help_text, *extra in args_env:
        env_value = os.environ.get(env)
        if env_value is not None:
            if type_ == bool:
                default = env_value.lower() in ('true', '1', 'yes')
            else:
                default = type_(env_value)
        if extra and extra[0]:  # Check if there are choices for this argument
            parser.add_argument(arg, type=type_, default=default, help=help_text, choices=extra[0])
        else:
            if type_ == bool:
                # For boolean flags, use store_true action
                parser.add_argument(arg, action='store_true', default=default, help=help_text)
            else:
                parser.add_argument(arg, type=type_, default=default, help=help_text)

    # Special handling for best_of_n to support both formats
    best_of_n_default = int(os.environ.get("OPTILLM_BEST_OF_N", 3))
    parser.add_argument("--best-of-n", "--best_of_n", dest="best_of_n", type=int, default=best_of_n_default,
                        help="Number of samples for best_of_n approach")

    # Special handling for base_url to support both formats
    base_url_default = os.environ.get("OPTILLM_BASE_URL", "")
    parser.add_argument("--base-url", "--base_url", dest="base_url", type=str, default=base_url_default,
                        help="Base url for OpenAI compatible endpoint")

    # SSL configuration arguments
    ssl_verify_default = os.environ.get("OPTILLM_SSL_VERIFY", "true").lower() in ("true", "1", "yes")
    parser.add_argument("--ssl-verify", dest="ssl_verify", action="store_true" if ssl_verify_default else "store_false",
                        default=ssl_verify_default,
                        help="Enable SSL certificate verification (default: True)")
    parser.add_argument("--no-ssl-verify", dest="ssl_verify", action="store_false",
                        help="Disable SSL certificate verification")

    ssl_cert_path_default = os.environ.get("OPTILLM_SSL_CERT_PATH", "")
    parser.add_argument("--ssl-cert-path", dest="ssl_cert_path", type=str, default=ssl_cert_path_default,
                        help="Path to custom CA certificate bundle for SSL verification")

    # Use the function to get the default path
    default_config_path = get_config_path()

    # Batch mode arguments
    batch_mode_default = os.environ.get("OPTILLM_BATCH_MODE", "false").lower() == "true"
    batch_size_default = int(os.environ.get("OPTILLM_BATCH_SIZE", 4))
    batch_wait_ms_default = int(os.environ.get("OPTILLM_BATCH_WAIT_MS", 50))

    parser.add_argument("--batch-mode", action="store_true", default=batch_mode_default,
                        help="Enable automatic request batching (fail-fast, no fallback)")
    parser.add_argument("--batch-size", type=int, default=batch_size_default,
                        help="Maximum batch size for request batching")
    parser.add_argument("--batch-wait-ms", dest="batch_wait_ms", type=int, default=batch_wait_ms_default,
                        help="Maximum wait time in milliseconds for batch formation")

    # Special handling of all the CePO Configurations
    for field in fields(CepoConfig):
        parser.add_argument(f"--cepo_{field.name}",
                        dest=f"cepo_{field.name}",
                        type=field.type,
                        default=None,
                        help=f"CePO configuration for {field.name}")

    parser.add_argument("--cepo_config_file",
                    dest="cepo_config_file",
                    type=str,
                    default=default_config_path,
                    help="Path to CePO configuration file")

    args = parser.parse_args()

    if args.approach in CODE_EXECUTION_SLUGS and args.approach not in parse_slugs(args.enable_unsafe_plugins):
        parser.error(disabled_message(args.approach))

    # Convert argument names to match server_config keys
    args_dict = vars(args)
    for key in list(args_dict.keys()):
        new_key = key.replace("-", "_")
        if new_key != key:
            args_dict[new_key] = args_dict.pop(key)

    return args

def main():
    global server_config
    global cepo_config
    global request_batcher
    global conversation_logger
    # Call this function at the start of main()

    # Load plugins first so they're available in argument parser
    load_plugins()

    args = parse_args()
    # Update server_config with all argument values
    server_config.update(vars(args))

    # Reload plugins now that server_config reflects the CLI/env options, so
    # --enable-unsafe-plugins (and --plugins-dir) take effect for the loaded set.
    load_plugins()

    set_max_concurrent_calls(server_config['max_concurrent_calls'])

    port = server_config['port']

    # Initialize request batcher if batch mode is enabled
    if server_config.get('batch_mode', False):
        logger.info(f"Batch mode enabled: size={server_config['batch_size']}, "
                   f"wait={server_config['batch_wait_ms']}ms")
        request_batcher = RequestBatcher(
            max_batch_size=server_config['batch_size'],
            max_wait_ms=server_config['batch_wait_ms'],
            enable_logging=True
        )

        # Set up the batch processor function
        def process_batch_requests(batch_requests):
            """
            Process a batch of requests using true batching when possible

            Args:
                batch_requests: List of request data dictionaries

            Returns:
                List of response dictionaries
            """
            import time
            from optillm.batching import BatchingError

            if not batch_requests:
                return []

            logger.info(f"Processing batch of {len(batch_requests)} requests")

            # Check if we can use true batching (all requests compatible and using 'none' approach)
            can_use_true_batching = True
            first_req = batch_requests[0]

            # Check compatibility across all requests
            for req_data in batch_requests:
                if (req_data['stream'] or
                    req_data['approaches'] != first_req['approaches'] or
                    req_data['operation'] != first_req['operation'] or
                    req_data['model'] != first_req['model']):
                    can_use_true_batching = False
                    break

            # For now, implement sequential processing but with proper infrastructure
            # TODO: Implement true PyTorch/MLX batching in next phase
            responses = []

            for i, req_data in enumerate(batch_requests):
                try:
                    logger.debug(f"Processing batch request {i+1}/{len(batch_requests)}")

                    # Extract request parameters
                    system_prompt = req_data['system_prompt']
                    initial_query = req_data['initial_query']
                    client = req_data['client']
                    model = req_data['model']
                    request_config = req_data['request_config']
                    approaches = req_data['approaches']
                    operation = req_data['operation']
                    n = req_data['n']
                    stream = req_data['stream']

                    # Validate request
                    if stream:
                        raise BatchingError("Streaming requests cannot be batched")

                    # Check if any of the approaches is 'none'
                    contains_none = any(approach == 'none' for approach in approaches)

                    if operation == 'SINGLE' and approaches[0] == 'none':
                        # The provider returns a full completion, including all n choices and usage.
                        result, _ = execute_single_approach(
                            approaches[0], system_prompt, initial_query, client, model, request_config,
                            messages=req_data['messages'])
                        responses.append(result)
                        continue
                    elif operation == 'AND' or operation == 'OR':
                        if contains_none:
                            raise ValueError("'none' approach cannot be combined with other approaches")
                        # Handle non-none approaches with n attempts
                        result, completion_tokens = execute_n_times(
                            n, approaches, operation, system_prompt, initial_query, client, model, request_config)
                    else:
                        # Handle non-none approaches with n attempts
                        result, completion_tokens = execute_n_times(
                            n, approaches, operation, system_prompt, initial_query, client, model, request_config)

                    # Convert tagged conversation to messages format if needed
                    if isinstance(result, list):
                        processed_response = tagged_conversation_to_messages(result)
                        if processed_response != result:  # Only process if format changed
                            result = [msg[-1]['content'] if isinstance(msg, list) and msg else msg
                                    for msg in processed_response]
                    else:
                        messages = tagged_conversation_to_messages(result)
                        if isinstance(messages, list) and messages:  # Only process if format changed
                            result = messages[-1]['content']

                    # Generate the response in OpenAI format
                    if isinstance(result, list):
                        choices = []
                        for j, res in enumerate(result):
                            choices.append({
                                "index": j,
                                "message": {
                                    "role": "assistant",
                                    "content": res
                                },
                                "finish_reason": "stop"
                            })
                    else:
                        choices = [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": result
                            },
                            "finish_reason": "stop"
                        }]

                    completion_tokens = completion_tokens if isinstance(completion_tokens, int) else 0
                    prompt_tokens = _count_prompt_tokens(client, system_prompt, initial_query)
                    response_dict = {
                        "id": f"chatcmpl-{int(time.time()*1000)}-{i}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": model,
                        "choices": choices,
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens
                        }
                    }

                    responses.append(response_dict)

                except Exception as e:
                    logger.error(f"Error processing batch request {i+1}: {e}")
                    raise BatchingError(f"Failed to process request {i+1}: {str(e)}")

            logger.info(f"Completed batch processing of {len(responses)} requests")
            return responses

        # Set the processor function on the batcher
        request_batcher.set_processor(process_batch_requests)

    # Set logging level from user request
    logging_level = server_config['log']
    if logging_level in logging_levels.keys():
        # Set the root logger so approach and plugin loggers inherit the level too
        logging.getLogger().setLevel(logging_levels[logging_level])
        logger.setLevel(logging_levels[logging_level])

    # Initialize conversation logger if enabled
    global conversation_logger
    conversation_logger = ConversationLogger(
        log_dir=Path(server_config['conversation_log_dir']),
        enabled=server_config['log_conversations']
    )
    # Set the global logger instance for access from approach modules
    optillm.conversation_logger.set_global_logger(conversation_logger)
    if server_config['log_conversations']:
        logger.info(f"Conversation logging enabled. Logs will be saved to: {server_config['conversation_log_dir']}")

    # set and log the cepo configs
    cepo_config = init_cepo_config(server_config)
    if args.approach == 'cepo':
        logger.info(f"CePO Config: {cepo_config}")

    logger.info(f"Starting server with approach: {server_config['approach']}")
    server_config_clean = server_config.copy()
    if server_config_clean['optillm_api_key']:
        server_config_clean['optillm_api_key'] = '[REDACTED]'
    logger.info(f"Server configuration: {server_config_clean}")
    if server_config['host'] not in ('127.0.0.1', 'localhost', '::1') and not server_config['optillm_api_key']:
        logger.warning(f"Listening on {server_config['host']} without authentication: anyone who can reach this "
                       "port can use your provider account. Set --optillm-api-key to require a key.")

    # Launch GUI if requested
    if server_config.get('launch_gui'):
        try:
            import gradio as gr
            # Start server in a separate thread
            import threading
            host = server_config['host']
            server_thread = threading.Thread(target=app.run, kwargs={'host': host, 'port': port})
            server_thread.daemon = True
            server_thread.start()

            # Configure the base URL for the Gradio interface
            base_url = f"http://localhost:{port}/v1"
            logger.info(f"Launching Gradio interface connected to {base_url}")

            # Create custom chat function with extended timeout
            def chat_with_optillm(message, history):
                import httpx
                from openai import OpenAI

                # Create client with extended timeout and no retries
                custom_client = OpenAI(
                    api_key="optillm",
                    base_url=base_url,
                    timeout=httpx.Timeout(1800.0, connect=5.0),  # 30 min timeout
                    max_retries=0  # No retries - prevents duplicate requests
                )

                # Convert history to messages format
                messages = []
                for h in history:
                    if h[0]:  # User message
                        messages.append({"role": "user", "content": h[0]})
                    if h[1]:  # Assistant message
                        messages.append({"role": "assistant", "content": h[1]})
                messages.append({"role": "user", "content": message})

                # Make request
                try:
                    response = custom_client.chat.completions.create(
                        model=server_config['model'],
                        messages=messages
                    )
                    return response.choices[0].message.content
                except Exception as e:
                    return f"Error: {str(e)}"

            # Create Gradio interface with queue for long operations
            demo = gr.ChatInterface(
                chat_with_optillm,
                title="OptILLM Chat Interface",
                description=f"Connected to OptILLM proxy at {base_url}"
            )
            demo.queue()  # Enable queue to handle long operations properly
            demo.launch(server_name=host, share=False)
        except ImportError:
            logger.error("Gradio is required for GUI. Install it with: pip install gradio")
            return

    app.run(host=server_config['host'], port=port)

if __name__ == "__main__":
    main()
