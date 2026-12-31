#!/usr/bin/env python3
"""
Tests for provider health checking.

routing.health_check.timeout is documented in the proxy README, in
proxy/example_config.yaml and in the auto-generated default config, and
ProxyClient passes it into HealthChecker -- but _check_provider ignored it,
so a hung provider blocked the sequential check loop indefinitely and other
providers never got their recovery re-checks. Regression guard for that.
"""

import os
import sys
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optillm.plugins.proxy.client import ProxyClient
from optillm.plugins.proxy.config import ProxyConfig
from optillm.plugins.proxy.health import HealthChecker


def make_provider(name="slow", list_side_effect=None):
    provider = MagicMock()
    provider.name = name
    provider.is_healthy = True
    provider.last_error = None
    provider.client.models.list.side_effect = list_side_effect
    return provider


class TestHealthCheckTimeout(unittest.TestCase):
    def test_check_provider_uses_configured_timeout(self):
        provider = make_provider()
        checker = HealthChecker(providers=[provider], enabled=True, interval=30, timeout=7)
        checker._check_provider(provider)
        provider.client.models.list.assert_called_once_with(timeout=7)

    def test_failure_marks_unhealthy_and_records_error(self):
        provider = make_provider(list_side_effect=Exception("connection refused"))
        checker = HealthChecker(providers=[provider], enabled=True, interval=30, timeout=5)
        checker._check_provider(provider)
        self.assertFalse(provider.is_healthy)
        self.assertIn("connection refused", provider.last_error)

    def test_recovery_clears_last_error(self):
        provider = make_provider()
        provider.is_healthy = False
        provider.last_error = "Timeout: Request to slow timed out after 30s"
        checker = HealthChecker(providers=[provider], enabled=True, interval=30, timeout=5)
        checker._check_provider(provider)
        self.assertTrue(provider.is_healthy)
        self.assertIsNone(provider.last_error)


class TestHealthCheckTimeoutWiring(unittest.TestCase):
    """routing.health_check.timeout must reach HealthChecker from config."""

    def test_timeout_from_config_reaches_health_checker(self):
        config = ProxyConfig._validate_config(ProxyConfig._apply_defaults({
            "providers": [{"name": "local", "base_url": "http://localhost:8080/v1", "api_key": "none"}],
            "routing": {"health_check": {"enabled": False, "timeout": 7}},
        }))
        client = ProxyClient(config, fallback_client=None)
        self.assertEqual(client.health_checker.timeout, 7)


if __name__ == "__main__":
    unittest.main()
