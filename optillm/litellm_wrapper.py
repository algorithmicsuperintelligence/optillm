import logging
import os
import random
import re
import time
import litellm
from litellm import completion
from litellm.utils import get_valid_models
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

# Configure litellm to drop unsupported parameters
litellm.drop_params = True

SAFETY_SETTINGS = [
    {"category": cat, "threshold": "BLOCK_NONE"}
    for cat in [
        "HARM_CATEGORY_HARASSMENT",
        "HARM_CATEGORY_HATE_SPEECH",
        "HARM_CATEGORY_SEXUALLY_EXPLICIT",
        "HARM_CATEGORY_DANGEROUS_CONTENT"
    ]
]

# Parameters forwarded to LiteLLM. LiteLLM also accepts endpoints, credentials
# and fallback models as keyword arguments, and optillm requests can carry
# arbitrary extra fields, so only known generation parameters are passed on.
FORWARDED_PARAMS = frozenset({
    'temperature', 'top_p', 'top_k', 'min_p', 'n', 'stream', 'stream_options', 'stop', 'seed',
    'max_tokens', 'max_completion_tokens', 'presence_penalty', 'frequency_penalty',
    'repetition_penalty', 'logit_bias', 'logprobs', 'top_logprobs', 'response_format',
    'tools', 'tool_choice', 'parallel_tool_calls', 'functions', 'function_call',
    'reasoning_effort', 'reasoning', 'thinking', 'modalities', 'audio', 'prediction',
    'service_tier', 'web_search_options', 'user', 'timeout', 'extra_headers', 'extra_body',
})

RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504, 529})

def _completion_with_retries(**kwargs):
    """Retry throttled and transient failures with backoff, like the OpenAI client does."""
    from optillm.server import server_config
    max_retries = max(0, server_config.get('max_retries', 2))
    for attempt in range(max_retries + 1):
        try:
            return completion(**kwargs)
        except Exception as e:
            if attempt >= max_retries or getattr(e, 'status_code', None) not in RETRYABLE_STATUS_CODES:
                raise
            delay = min(2 ** attempt, 30) * random.uniform(0.75, 1.25)
            logger.warning(f"Provider returned {e.status_code}, retrying in {delay:.1f}s ({attempt + 1}/{max_retries})")
            time.sleep(delay)

class LiteLLMWrapper:
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None):
        self.api_key = api_key
        self.base_url = base_url
        self.chat = self.Chat()
        # litellm.set_verbose=True

    class Chat:
        class Completions:
            @staticmethod
            def create(model: str, messages: List[Dict[str, str]], **kwargs):
                # Some LiteLLM providers call the model name itself when it is a URL
                if re.search(r'https?:', model, re.IGNORECASE):
                    raise ValueError("Model names cannot contain a URL")

                dropped = sorted(set(kwargs) - FORWARDED_PARAMS)
                if dropped:
                    logger.debug(f"Not forwarding parameters to LiteLLM: {dropped}")
                    kwargs = {k: v for k, v in kwargs.items() if k in FORWARDED_PARAMS}

                if model.startswith("gemini"):
                    response = _completion_with_retries(model=model, messages=messages, **kwargs, safety_settings=SAFETY_SETTINGS)
                else:
                    response = _completion_with_retries(model=model, messages=messages, **kwargs)
                # Convert LiteLLM response to match OpenAI response structure
                return response

        completions = Completions()

    class Models:
        @staticmethod
        def list():
            try:
                # Get all valid models from LiteLLM
                valid_models = get_valid_models()
                
                # Format the response to match OpenAI's API format
                model_list = []
                for model in valid_models:
                    model_list.append({
                        "id": model,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "litellm"
                    })
                
                return {
                    "object": "list",
                    "data": model_list
                }
            except Exception as e:
                # Fallback to a basic list if there's an error
                print(f"Error fetching LiteLLM models: {str(e)}")
                return {
                    "object": "list",
                    "data": [
                        {"id": "gpt-4o-mini", "object": "model", "created": int(time.time()), "owned_by": "litellm"},
                        {"id": "gpt-4o", "object": "model", "created": int(time.time()), "owned_by": "litellm"},
                        {"id": "command-nightly", "object": "model", "created": int(time.time()), "owned_by": "litellm"},
                        {"id": "claude-3-opus-20240229", "object": "model", "created": int(time.time()), "owned_by": "litellm"},
                        {"id": "claude-3-sonnet-20240229", "object": "model", "created": int(time.time()), "owned_by": "litellm"},
                        {"id": "gemini-1.5-pro-latest", "object": "model", "created": int(time.time()), "owned_by": "litellm"}
                    ]
                }
    models = Models()
