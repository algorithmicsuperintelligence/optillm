"""Shared pytest setup.

Every test_*.py file runs in the offline CI job unless it is listed here, so a
new test file is picked up without touching the workflow.
"""
import os
import sys

import pytest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(TESTS_DIR))
sys.path.append(TESTS_DIR)  # for test_utils

# Need a running optillm server, a downloaded model or the network
SERVER_TEST_FILES = {
    'test_api_compatibility.py',
    'test_conversation_logging_server.py',
    'test_deepconf.py',
    'test_json_plugin.py',
    'test_mars_parallel.py',
    'test_mcp_plugin.py',
    'test_n_parameter.py',
    'test_reasoning_integration.py',
    'test_reasoning_tokens.py',
}


def pytest_configure(config):
    config.addinivalue_line('markers', 'server: needs a running optillm server, a local model or the network')


def pytest_collection_modifyitems(items):
    for item in items:
        if os.path.basename(str(item.fspath)) in SERVER_TEST_FILES:
            item.add_marker(pytest.mark.server)
