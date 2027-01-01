"""Offline unit tests for LongCePO MapReduce neighbor summary windowing."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from optillm.plugins.longcepo.config import LongCepoConfig
from optillm.plugins.longcepo.mapreduce import mapreduce
from optillm.plugins.longcepo.utils import CBLog


def _make_response(text: str, completion_tokens: int = 5, total_tokens: int = 10):
    choice = SimpleNamespace(
        message=SimpleNamespace(content=text),
        finish_reason="stop",
    )
    usage = SimpleNamespace(
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )
    return SimpleNamespace(choices=[choice], usage=usage)


class _WhitespaceTokenizer:
    def encode(self, text: str, **kwargs):
        return text.split()


class _RecordingClient:
    """Stub client that returns per-chunk summaries and records map prompts."""

    def __init__(self, summary_by_marker):
        self.summary_by_marker = summary_by_marker
        self.map_prompts = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        user_prompt = kwargs["messages"][-1]["content"]
        if "2-3 sentence summary" in user_prompt:
            for marker, summary in self.summary_by_marker.items():
                if marker in user_prompt:
                    return _make_response(summary)
        if "Previous portion summaries:" in user_prompt:
            self.map_prompts.append(user_prompt)
            return _make_response("Answer: ok")
        return _make_response("Answer: ok")


@pytest.mark.parametrize(
    "num_chunks, num_neighbors, expected_indices",
    [
        # Single chunk: must still receive its own summary instead of ""
        (1, 1, [[0]]),
        (1, 5, [[0]]),
        # Multi-chunk: every chunk includes num_neighbors before and after
        (4, 1, [[0, 1], [0, 1, 2], [1, 2, 3], [2, 3]]),
        (4, 0, [[0], [1], [2], [3]]),
        (5, 5, [[0, 1, 2, 3, 4]] * 5),
    ],
)
def test_mapreduce_neighbor_summary_window_includes_current_and_right_neighbors(
    num_chunks, num_neighbors, expected_indices
):
    config = LongCepoConfig(
        num_neighbor_summaries=num_neighbors,
        max_context_window=100000,
        max_output_tokens=128,
    )
    markers = [f"CHUNK_MARKER_{i}" for i in range(num_chunks)]
    summary_by_marker = {
        f"CHUNK_MARKER_{i}": f"SUMMARY_{i}" for i in range(num_chunks)
    }
    chunks = [f"Body {m}" for m in markers]

    captured_map_args = []

    def fake_concurrent_map(
        gen_function,
        client,
        model,
        context_chunks,
        query,
        system_prompt,
        cb_log,
        summaries_per_chunk=None,
        workers=16,
    ):
        if summaries_per_chunk is None:
            return [summary_by_marker[m] for m in markers], cb_log
        captured_map_args.extend(summaries_per_chunk)
        return ["Answer: done"] * len(context_chunks), cb_log

    upd_log = CBLog(llm_calls=1, total_tokens=10, completion_tokens=5)
    client = SimpleNamespace()
    with (
        patch(
            "optillm.plugins.longcepo.mapreduce.chunk_context",
            return_value=chunks,
        ),
        patch(
            "optillm.plugins.longcepo.mapreduce.concurrent_map",
            side_effect=fake_concurrent_map,
        ),
        patch(
            "optillm.plugins.longcepo.mapreduce.loop_until_match",
            return_value=("Answer: final", upd_log),
        ),
    ):
        answer, _ = mapreduce(
            system_prompt="sys",
            query="What is the answer?",
            context="unused",
            qa_history="",
            client=client,
            model="test-model",
            tokenizer=_WhitespaceTokenizer(),
            longcepo_config=config,
            cb_log=CBLog(),
        )

    assert answer == "final"
    expected_strings = [
        "\n\n".join(f"SUMMARY_{i}" for i in group)
        for group in expected_indices
    ]
    assert captured_map_args == expected_strings


def test_mapreduce_passes_last_chunk_own_summary_to_map_prompt():
    """End-to-end offline check through real concurrent_map and map_prompt."""
    config = LongCepoConfig(
        num_neighbor_summaries=1,
        max_context_window=100000,
        max_output_tokens=128,
    )
    chunks = ["Alpha content", "Beta content", "Gamma content"]
    summary_by_marker = {
        "Alpha content": "Summary alpha",
        "Beta content": "Summary beta",
        "Gamma content": "Summary gamma",
    }
    client = _RecordingClient(summary_by_marker)

    with patch(
        "optillm.plugins.longcepo.mapreduce.chunk_context",
        return_value=chunks,
    ):
        answer, _ = mapreduce(
            system_prompt="sys",
            query="Find gamma fact",
            context="unused",
            qa_history="",
            client=client,
            model="test-model",
            tokenizer=_WhitespaceTokenizer(),
            longcepo_config=config,
            cb_log=CBLog(),
        )

    assert answer == "ok"
    assert len(client.map_prompts) == 3
    # Chunk 1 should see its right neighbor "Summary gamma"
    assert "Summary gamma" in client.map_prompts[1]
    # Last chunk (index 2) must see both its left neighbor and its own summary
    assert "Summary beta" in client.map_prompts[2]
    assert "Summary gamma" in client.map_prompts[2]
