"""
Offline unit tests for requests with more than one system message.

Approaches take a single system prompt, so all system messages have to be
combined. Uses the Flask test client with a mocked approach (no network, no model).
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
from unittest.mock import patch

from optillm import server


class TestMultipleSystemMessages(unittest.TestCase):

    def test_all_system_messages_reach_the_approach(self):
        with patch.object(server, 'get_config', return_value=(object(), 'optillm')), \
                patch.object(server, 're2_approach', return_value=("ok", 1)) as approach, \
                patch.dict(server.server_config, {'optillm_api_key': ''}):
            response = server.app.test_client().post('/v1/chat/completions', json={
                "model": "gpt-4o-mini",
                "optillm_approach": "re2",
                "messages": [
                    {"role": "system", "content": "Answer in French."},
                    {"role": "system", "content": [{"type": "text", "text": "Today is Monday."}]},
                    {"role": "user", "content": "Hello"},
                ]})

        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        system_prompt, initial_query = approach.call_args.args[:2]
        self.assertEqual(system_prompt, "Answer in French.\n\nToday is Monday.")
        self.assertEqual(initial_query, "User: Hello")

    def test_empty_system_message_does_not_clear_the_prompt(self):
        for content in (None, "", []):
            with self.subTest(content=content):
                system_prompt, _, _ = server.parse_conversation([
                    {"role": "system", "content": "Be brief."},
                    {"role": "system", "content": content},
                    {"role": "user", "content": "Hello"},
                ])
                self.assertEqual(system_prompt, "Be brief.")

    def test_later_system_message_keeps_the_selected_approach(self):
        system_prompt, _, approach = server.parse_conversation([
            {"role": "system", "content": "<optillm_approach>re2</optillm_approach>Be brief."},
            {"role": "system", "content": "Today is Monday."},
            {"role": "user", "content": "Hello"},
        ])
        self.assertEqual(system_prompt, "Be brief.\n\nToday is Monday.")
        self.assertEqual(approach, "re2")

    def test_last_system_message_with_a_tag_selects_the_approach(self):
        system_prompt, _, approach = server.parse_conversation([
            {"role": "system", "content": "<optillm_approach>re2</optillm_approach>"},
            {"role": "system", "content": "<optillm_approach>moa</optillm_approach>Be brief."},
            {"role": "user", "content": "Hello"},
        ])
        self.assertEqual(system_prompt, "Be brief.")
        self.assertEqual(approach, "moa")

    def test_single_system_message_is_unchanged(self):
        system_prompt, _, approach = server.parse_conversation([
            {"role": "system", "content": " Be brief.\n"},
            {"role": "user", "content": "Hello"},
        ])
        self.assertEqual(system_prompt, " Be brief.\n")
        self.assertIsNone(approach)


if __name__ == '__main__':
    unittest.main()
