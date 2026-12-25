# Contributing to OptiLLM

Thank you for your interest in contributing. Bug fixes, new techniques, plugins, benchmark results, and documentation improvements are all welcome.

Looking for a place to start? Try the [good first issues](https://github.com/algorithmicsuperintelligence/optillm/labels/good%20first%20issue). For larger changes, open an issue or a [discussion](https://github.com/algorithmicsuperintelligence/optillm/discussions) first so we can agree on the approach.

## Development setup

Requires Python 3.10+. Fork the repository, then:

```bash
git clone https://github.com/<your-username>/optillm.git
cd optillm
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r tests/requirements.txt
pip install -e .
```

## Running tests

These need no API key or running server:

```bash
export OPTILLM_API_KEY=optillm
python -m pytest tests -m "not server"
```

See [tests/README.md](tests/README.md) for the integration tests, which need a running server.

## Adding a technique or plugin

Most new ideas fit best as a plugin. Add `optillm/plugins/<name>_plugin.py` with a `SLUG` and a `run` function, and OptiLLM loads it automatically:

```python
from typing import Tuple

SLUG = "my_plugin"

def run(system_prompt: str, initial_query: str, client, model: str, request_config: dict = None) -> Tuple[str, int]:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": initial_query},
        ],
    )
    return response.choices[0].message.content, response.usage.completion_tokens
```

Users can then call it with `model="my_plugin-gpt-4o-mini"`. Please also:

- Add tests. CI runs every `tests/test_*.py` file automatically. If yours needs a server, a model or the network, list it in `tests/conftest.py` and add it to the integration job in `.github/workflows/test.yml`.
- `tests/test_regression_matrix.py` runs every approach and plugin through the API with a stub provider, and picks up new ones on its own. If your plugin cannot run offline, add it to `NOT_OFFLINE` there with the reason.
- Add a row to the Plugins or Techniques table in the README.
- Link the paper if the technique is based on one, and add it to the README's References so users can cite it.
- Include the model, benchmark, and settings with any performance claim so others can reproduce it.

## Pull requests

1. Create a branch from `main`.
2. Keep the change focused on one thing.
3. Run the tests above.
4. Open a pull request that explains what changed and why.

## Reporting problems

- **Bugs and feature requests:** [open an issue](https://github.com/algorithmicsuperintelligence/optillm/issues/new/choose).
- **Security vulnerabilities:** report them privately, as described in [SECURITY.md](SECURITY.md).

## Code of conduct

Please be respectful and considerate of others. We aim to keep this a welcoming and inclusive project for everyone.
