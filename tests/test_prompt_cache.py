#!/usr/bin/env python3
"""
Regression tests for PromptCache keying (issue #385).

The cache signature used to be the sorted set of distinct
lower-cased words, so prompts with the same words in a different
order (or differing only in repeated words or case) shared one
cache entry and could be served each other's reply. The signature
is now a hash of the exact prompt text.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optillm.inference import PromptCache


class TestPromptCacheKeying(unittest.TestCase):
    def setUp(self):
        self.cache = PromptCache()

    def test_exact_prompt_hits(self):
        prompt = "Transfer 100 dollars from account A to account B and confirm"
        self.cache.add_to_cache(prompt, "REPLY: funds moved A to B", 0.2, 0.9)
        self.assertEqual(
            self.cache.get_cached_response(prompt, 0.2, 0.9),
            "REPLY: funds moved A to B",
        )

    def test_reordered_words_do_not_share_an_entry(self):
        prompt_a = "Transfer 100 dollars from account A to account B and confirm"
        prompt_b = "Transfer 100 dollars from account B to account A and confirm"
        self.cache.add_to_cache(prompt_a, "REPLY: funds moved A to B", 0.2, 0.9)
        self.assertIsNone(self.cache.get_cached_response(prompt_b, 0.2, 0.9))

    def test_repeated_words_do_not_share_an_entry(self):
        self.cache.add_to_cache("this is very good", "REPLY", 0.2, 0.9)
        self.assertIsNone(
            self.cache.get_cached_response("this is very very good", 0.2, 0.9))

    def test_case_does_not_share_an_entry(self):
        self.cache.add_to_cache("What is the capital of France?", "Paris", 0.2, 0.9)
        self.assertIsNone(
            self.cache.get_cached_response(
                "what is the capital of france?", 0.2, 0.9))

    def test_sampling_tolerance_unchanged(self):
        prompt = "Summarise this document"
        self.cache.add_to_cache(prompt, "REPLY", 0.2, 0.9)
        # Within the existing 0.1 tolerance: hit. Far outside: miss.
        self.assertEqual(
            self.cache.get_cached_response(prompt, 0.25, 0.85), "REPLY")
        self.assertIsNone(self.cache.get_cached_response(prompt, 0.9, 0.9))


if __name__ == "__main__":
    unittest.main()
