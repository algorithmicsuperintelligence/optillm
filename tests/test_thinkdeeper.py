"""Offline regression tests for ThinkDeeperProcessor."""

from types import SimpleNamespace

import torch

from optillm.thinkdeeper import ThinkDeeperProcessor, thinkdeeper_decode


class _FakeTokenizer:
    """Minimal tokenizer that mimics a BOS-prepending tokenizer unless disabled."""

    BOS_ID = 1
    EOS_ID = 2
    VOCAB = {
        "<think>": 10,
        "</think>": 11,
        "Wait,": 12,
        "Alternatively,": 13,
        "step": 14,
        "done": 15,
    }
    INV_VOCAB = {v: k for k, v in VOCAB.items()}

    def __init__(self):
        self.chat_template = None
        self._next_id = 100

    def encode(self, text: str, add_special_tokens: bool = True):
        ids = []
        for part in text.split():
            if part not in self.VOCAB:
                self.VOCAB[part] = self._next_id
                self.INV_VOCAB[self._next_id] = part
                self._next_id += 1
            ids.append(self.VOCAB[part])
        if add_special_tokens:
            return [self.BOS_ID] + ids
        return ids

    def decode(self, token_ids):
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        return "".join(self.INV_VOCAB.get(i, "") for i in token_ids)

    def apply_chat_template(
        self, messages, continue_final_message=False, return_tensors=None
    ):
        del continue_final_message
        seq_len = max(2, sum(len(m["content"].split()) for m in messages))
        data = torch.tensor([[self.VOCAB["<think>"]] * seq_len], dtype=torch.long)
        if return_tensors == "pt":
            return SimpleNamespace(input_ids=data)
        return data


class _ScriptedModel:
    """Tiny offline model emitting a deterministic sequence of next tokens."""

    def __init__(self, emitted_tokens, eos_token_id=2, vocab_size=200):
        self._emitted = iter(emitted_tokens)
        self._vocab_size = vocab_size
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(eos_token_id=eos_token_id)
        self.seen_input_sequences = []

    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        del past_key_values, use_cache
        self.seen_input_sequences.append(input_ids[0].tolist())
        logits = torch.full((1, input_ids.shape[1], self._vocab_size), -100.0)
        next_tok = next(self._emitted)
        logits[0, -1, next_tok] = 100.0
        return SimpleNamespace(logits=logits, past_key_values=None)


def test_reasoning_effort_does_not_mutate_caller_messages():
    tokenizer = _FakeTokenizer()
    model = _ScriptedModel(
        emitted_tokens=[
            tokenizer.VOCAB["step"],
            tokenizer.VOCAB["</think>"],
            tokenizer.VOCAB["done"],
            tokenizer.EOS_ID,
        ]
    )
    processor = ThinkDeeperProcessor(
        {"min_thinking_tokens": 1, "max_thinking_tokens": 10, "max_thoughts": 5},
        tokenizer,
        model,
    )
    messages = [{"role": "user", "content": "What is 2 + 2?"}]
    original = [dict(m) for m in messages]

    processor.reasoning_effort(messages)

    assert messages == original


def test_reasoning_effort_resets_thought_count_and_sequence_between_calls():
    tokenizer = _FakeTokenizer()
    wait_id = tokenizer.VOCAB["Wait,"]
    step_id = tokenizer.VOCAB["step"]
    end_id = tokenizer.VOCAB["</think>"]
    done_id = tokenizer.VOCAB["done"]

    # Call 1 hits max_thoughts=1 via "Wait,"; call 2 has no switches and must not
    # immediately force </think> from stale thought_count.
    model = _ScriptedModel(
        emitted_tokens=[
            wait_id, end_id, done_id, tokenizer.EOS_ID,
            step_id, end_id, done_id, tokenizer.EOS_ID,
        ]
    )
    processor = ThinkDeeperProcessor(
        {
            "min_thinking_tokens": 1,
            "max_thinking_tokens": 100,
            "max_thoughts": 1,
            "thought_switch_tokens": ["Wait,"],
        },
        tokenizer,
        model,
    )

    out1, _ = processor.reasoning_effort([{"role": "user", "content": "Q1"}])
    assert out1 == "<think>\nWait,</think>done"

    out2, _ = processor.reasoning_effort([{"role": "user", "content": "Q2"}])
    assert out2 == "<think>\nstep</think>done"
    assert processor.thought_count == 0


def test_thought_transition_encodes_without_special_tokens_and_clears_sequence():
    tokenizer = _FakeTokenizer()
    wait_id = tokenizer.VOCAB["Wait,"]
    alt_id = tokenizer.VOCAB["Alternatively,"]
    step_id = tokenizer.VOCAB["step"]
    end_id = tokenizer.VOCAB["</think>"]
    done_id = tokenizer.VOCAB["done"]

    # Step 1: emits "Wait," -> current_sequence=[wait_id], n_thinking_tokens=1.
    # Step 2: emits "</think>" while n_thinking_tokens=1 < min_thinking_tokens=3,
    # triggering thought transition with replacement="Alternatively,".
    # Step 3: emits "step" -> n_thinking_tokens=3.
    # Step 4: emits "</think>" naturally (now >= min_thinking_tokens).
    # Step 5: emits "done", then EOS.
    model = _ScriptedModel(
        emitted_tokens=[wait_id, end_id, step_id, end_id, done_id, tokenizer.EOS_ID]
    )
    processor = ThinkDeeperProcessor(
        {
            "min_thinking_tokens": 3,
            "max_thinking_tokens": 20,
            "max_thoughts": 10,
            "thought_switch_tokens": ["Alternatively,", "Alternatively, step"],
        },
        tokenizer,
        model,
    )

    _, thinking_tokens = processor.reasoning_effort(
        [{"role": "user", "content": "Explain."}]
    )

    # Replacement input fed into model on step 3 must NOT contain BOS_ID.
    # seen_input_sequences[0] is prompt, [1] is [wait_id], [2] is replacement.
    assert tokenizer.BOS_ID not in model.seen_input_sequences[2]
    assert model.seen_input_sequences[2] == [alt_id]
    # 1 ("Wait,") + 1 (replacement "Alternatively," without BOS) + 1 ("step") = 3
    assert thinking_tokens == 3
    # Clearing current_sequence on replacement leaves [step_id, end_id] after steps 3-4.
    assert processor.current_sequence == [step_id, end_id]


def test_stops_on_list_eos_token_id():
    tokenizer = _FakeTokenizer()
    step_id = tokenizer.VOCAB["step"]
    end_id = tokenizer.VOCAB["</think>"]
    done_id = tokenizer.VOCAB["done"]
    alt_eos = 99

    model = _ScriptedModel(
        emitted_tokens=[step_id, end_id, done_id, alt_eos],
        eos_token_id=[tokenizer.EOS_ID, alt_eos],
    )
    processor = ThinkDeeperProcessor(
        {"min_thinking_tokens": 1, "max_thinking_tokens": 10, "max_thoughts": 5},
        tokenizer,
        model,
    )

    response, _ = processor.reasoning_effort([{"role": "user", "content": "Hi"}])
    assert response == "<think>\nstep</think>done"


def test_empty_thought_switch_tokens_does_not_crash():
    tokenizer = _FakeTokenizer()
    step_id = tokenizer.VOCAB["step"]
    end_id = tokenizer.VOCAB["</think>"]
    done_id = tokenizer.VOCAB["done"]

    model = _ScriptedModel(
        emitted_tokens=[step_id, end_id, done_id, tokenizer.EOS_ID]
    )
    processor = ThinkDeeperProcessor(
        {
            "min_thinking_tokens": 10,
            "max_thinking_tokens": 20,
            "thought_switch_tokens": [],
        },
        tokenizer,
        model,
    )

    response, _ = processor.reasoning_effort([{"role": "user", "content": "Hi"}])
    assert response == "<think>\nstep</think>done"


def test_thinkdeeper_decode_does_not_mutate_messages():
    tokenizer = _FakeTokenizer()
    model = _ScriptedModel(
        emitted_tokens=[
            tokenizer.VOCAB["step"],
            tokenizer.VOCAB["</think>"],
            tokenizer.VOCAB["done"],
            tokenizer.EOS_ID,
        ]
    )
    messages = [{"role": "user", "content": "What is 2 + 2?"}]
    original = [dict(m) for m in messages]

    response, tokens = thinkdeeper_decode(
        model,
        tokenizer,
        messages,
        request_config={
            "min_thinking_tokens": 1,
            "max_thinking_tokens": 10,
            "max_thoughts": 5,
        },
    )

    assert response == "<think>\nstep</think>done"
    assert tokens == 1
    assert messages == original
