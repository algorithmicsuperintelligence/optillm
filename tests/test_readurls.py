"""Tests for how the readurls plugin finds URLs and inserts their content."""
from unittest.mock import patch

from optillm.plugins import readurls_plugin


def run_with_fake_fetch(query):
    with patch.object(readurls_plugin, 'fetch_webpage_content',
                      side_effect=lambda url: f"page {url.rsplit('/', 1)[-1]}") as fetch:
        result, tokens = readurls_plugin.run("", query)
    assert tokens == 0
    return result, [call.args[0] for call in fetch.call_args_list]


def test_url_that_prefixes_another_url():
    result, fetched = run_with_fake_fetch(
        "Compare https://a.example/docs and https://a.example/docs/api")
    assert result == (
        "Compare https://a.example/docs [Content from a.example: page docs]"
        " and https://a.example/docs/api [Content from a.example: page api]")
    assert fetched == ["https://a.example/docs", "https://a.example/docs/api"]


def test_repeated_url_is_fetched_and_annotated_once():
    result, fetched = run_with_fake_fetch(
        "https://a.example/x is new. Summarise https://a.example/x")
    assert result == (
        "https://a.example/x [Content from a.example: page x] is new."
        " Summarise https://a.example/x")
    assert fetched == ["https://a.example/x"]


def test_sentence_punctuation_is_not_part_of_the_url():
    for mark in [".", "?", "!", ":", ";", ",", ")."]:
        result, fetched = run_with_fake_fetch(f"See https://a.example/page{mark}")
        assert fetched == ["https://a.example/page"], mark
        assert result == f"See https://a.example/page [Content from a.example: page page]{mark}"


def test_query_string_is_kept():
    _, fetched = run_with_fake_fetch("Open https://a.example/s?q=1.5&n=2.")
    assert fetched == ["https://a.example/s?q=1.5&n=2"]
