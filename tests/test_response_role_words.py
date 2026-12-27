"""
Offline unit tests for the conversion of tagged "User:"/"Assistant:" output back
to plain text. A response that merely mentions these words must be returned
unchanged; only output that begins with a tag is treated as a transcript.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest

from optillm.server import _normalize_response_texts


class TestResponseRoleWords(unittest.TestCase):

    def test_line_starting_with_role_word_keeps_whole_answer(self):
        text = "Add this to the config file:\nUser: admin\nPort: 8080"
        self.assertEqual(_normalize_response_texts(text), text)

    def test_role_word_inside_code_keeps_whole_answer(self):
        text = "```python\nprint(f\"User: {name}\")\n```"
        self.assertEqual(_normalize_response_texts(text), text)

    def test_identifier_ending_in_role_word_keeps_whole_answer(self):
        text = "The log line reads SuperUser: enabled."
        self.assertEqual(_normalize_response_texts(text), text)

    def test_list_of_responses_is_kept(self):
        texts = ["Set DB User: root", "Ask the Virtual Assistant: it knows."]
        self.assertEqual(_normalize_response_texts(list(texts)), texts)

    def test_leading_assistant_tag_is_still_removed(self):
        self.assertEqual(_normalize_response_texts("Assistant: 42"), "42")

    def test_echoed_transcript_still_returns_last_turn(self):
        text = "User: what is 6*7?\nAssistant: 42"
        self.assertEqual(_normalize_response_texts(text), "42")

    def test_mid_line_role_word_after_leading_tag_is_kept(self):
        text = "Assistant: the field is named User: in the form"
        self.assertEqual(
            _normalize_response_texts(text), "the field is named User: in the form")


if __name__ == "__main__":
    unittest.main()
