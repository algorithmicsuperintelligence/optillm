"""
Decides which code optillm may run: approaches and plugins that run
model-generated code, and Python files shipped inside a Hugging Face model.

The approaches and plugins run Python with the full privileges of the optillm process. Static checks
and separate processes do not contain that code, so each one stays off until the
operator enables it with --enable-unsafe-plugins (OPTILLM_ENABLE_UNSAFE_PLUGINS).

Every route to these slugs must go through this module: the server, the proxy
plugin's handler, the router plugin, and the functions that execute the code.
"""
import os
from typing import Set

CODE_EXECUTION_SLUGS = frozenset({"executecode", "coc", "z3"})


class CodeExecutionDisabledError(PermissionError):
    """Raised when a code-executing approach is used without being enabled."""


def parse_slugs(value: str) -> Set[str]:
    return {slug.strip() for slug in (value or '').split(',') if slug.strip()}


def enabled_slugs() -> Set[str]:
    # Imported lazily: optillm.server imports the approaches that use this module.
    from optillm.server import server_config
    # The env fallback covers plugin loading that happens before parse_args().
    return parse_slugs(server_config.get('enable_unsafe_plugins') or os.environ.get('OPTILLM_ENABLE_UNSAFE_PLUGINS', ''))


def is_disabled(slug) -> bool:
    """True if slug executes code and the operator has not enabled it."""
    return isinstance(slug, str) and slug in CODE_EXECUTION_SLUGS and slug not in enabled_slugs()


def disabled_message(slug: str) -> str:
    return (f"'{slug}' is disabled by default because it executes arbitrary code. "
            f"Start optillm with --enable-unsafe-plugins={slug} "
            f"(env: OPTILLM_ENABLE_UNSAFE_PLUGINS) to allow it.")


def require_enabled(slug: str) -> None:
    if is_disabled(slug):
        raise CodeExecutionDisabledError(disabled_message(slug))


def trusts_model_code(model_id: str) -> bool:
    """True if the operator chose this local model, so its own code may run.

    A request can name any Hugging Face model, and some ship Python that runs
    when they are loaded. Only the --model the server was started with and those
    in --trust-remote-code-models are allowed to do that.
    """
    from optillm.server import server_config
    listed = server_config.get('trust_remote_code_models') or os.environ.get('OPTILLM_TRUST_REMOTE_CODE_MODELS', '')
    # A LoRA model is named base+adapter; only the base model can ship code
    return model_id in {model.split('+')[0] for model in {server_config.get('model') or '', *parse_slugs(listed)}} - {''}


def untrusted_model_message(model_id: str) -> str:
    return (f"Model '{model_id}' ships custom code, which optillm does not run for models named in a request. "
            f"Start optillm with --model {model_id} or --trust-remote-code-models={model_id} "
            f"(env: OPTILLM_TRUST_REMOTE_CODE_MODELS) to allow it.")
