# OptiLLM Tests

This directory contains tests for the OptiLLM project.

## Structure

- `test.py` - Main comprehensive test suite for all OptiLLM approaches
- `test_cases.json` - Test cases for the main test suite
- `conftest.py` - Marks the tests that need a server; everything else runs offline
- `test_regression_matrix.py` - Every approach and plugin through the API with a stub provider
- `test_plugins.py` - Unit tests for plugin functionality
- `test_api_compatibility.py` - Tests for OpenAI API compatibility
- `test_n_parameter.py` - Tests for n parameter functionality (multiple completions)
- `test_approaches.py` - Unit tests for approach modules (no model inference required)
- `test_ci_quick.py` - Quick CI tests for imports and basic functionality
- `run_tests.sh` - Convenience script to run all tests
- `requirements.txt` - Test dependencies (pytest, etc.)

## Running Tests

### Prerequisites

1. Install test dependencies:
   ```bash
   pip install -r tests/requirements.txt
   ```

2. Start the OptiLLM server:
   ```bash
   python optillm.py
   ```

### Run All Tests

```bash
./tests/run_tests.sh
```

### Run Specific Tests

```bash
# Everything that needs no server, model or network (about a minute)
pytest tests -m "not server"

# Every approach and plugin through the API, with a stub provider
pytest tests/test_regression_matrix.py

# One approach only
pytest tests/test_regression_matrix.py -k moa

# API tests (requires running server)
pytest tests/test_api_compatibility.py
```

### Run with coverage

```bash
pip install pytest-cov
pytest tests -m "not server" --cov=optillm --cov-report=html
```

## Main Test Suite

The main test suite (`test.py`) is located in the tests directory along with its test data (`test_cases.json`).

To run the main test suite from the project root:
```bash
python tests/test.py
```

Or from within the tests directory:
```bash
cd tests
python test.py
```

## CI/CD

Tests are automatically run on:
- Every push to the main branch
- Every pull request

The GitHub Actions workflow (`.github/workflows/test.yml`) runs:
1. Quick CI tests (imports and basic functionality)
2. Unit tests for plugins and approaches (no model inference required)
3. Integration tests with OpenAI API (only on PRs from same repository with secrets)

### CI Testing Strategy

To keep CI fast and reliable:
- Unit tests don't require model inference or a running server
- Integration tests only run with real API keys when available
- The main `tests/test.py` is used for comprehensive local testing
- For CI, we use simplified tests that verify structure and imports

## Writing New Tests

1. Add a `tests/test_*.py` file. CI runs it automatically, with no workflow change.
2. Use a stub provider client, so the test needs no API key.
3. If it needs a running server, a model or the network, list the file in `SERVER_TEST_FILES` in `tests/conftest.py` and add it to the integration job in `.github/workflows/test.yml`.
4. For a bug fix, check that the new test fails without the fix.

New approaches and plugins are picked up by `test_regression_matrix.py`. It checks that each one answers on every endpoint, streams, handles empty, truncated and failed provider responses, keeps requests separate, and is documented in the README.
