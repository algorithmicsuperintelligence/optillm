"""Offline unit tests for CePO per-step max_tokens and temperature configuration."""

from types import SimpleNamespace

from optillm.cepo.cepo import CepoConfig, generate_completion


def _make_response(text: str, completion_tokens: int = 10):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=text),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(completion_tokens=completion_tokens),
    )


class _RecordingClient:
    def __init__(self):
        self.calls = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return _make_response(f"response-{len(self.calls)}")


def _make_config(**overrides) -> CepoConfig:
    defaults = dict(
        bestofn_n=1,
        bestofn_temperature=0.1,
        bestofn_max_tokens=512,
        bestofn_rating_type="absolute",
        planning_n=1,
        planning_m=1,
        planning_temperature_step1=0.55,
        planning_temperature_step2=0.25,
        planning_temperature_direct_resp=0.1,
        planning_temperature_step3=0.1,
        planning_temperature_step4=0.0,
        planning_max_tokens_step1=1001,
        planning_max_tokens_step2=1002,
        planning_max_tokens_direct_resp=1005,
        planning_max_tokens_step3=1003,
        planning_max_tokens_step4=1004,
        use_plan_diversity=False,
        use_reasoning=False,
        use_reasoning_fallback=False,
        num_of_retries=0,
        rating_model=None,
        print_output=False,
    )
    defaults.update(overrides)
    return CepoConfig(**defaults)


def test_generate_completion_uses_per_step_max_tokens_and_temperature():
    client = _RecordingClient()
    config = _make_config()

    answer, tokens, _ = generate_completion(
        system_prompt="sys",
        task="Compute 2 + 2.",
        client=client,
        model="test-model",
        cepo_config=config,
    )

    assert answer == "response-4"
    assert tokens == 40
    assert len(client.calls) == 4
    observed = [
        (call["max_tokens"], call["temperature"])
        for call in client.calls
    ]
    assert observed == [
        (1001, 0.55),
        (1002, 0.25),
        (1003, 0.1),
        (1004, 0.0),
    ]


def test_generate_completion_skips_step1_without_sending_zero_max_tokens():
    """Setting planning_max_tokens_step1=0 skips Step 1 while Steps 2-4 still run."""
    client = _RecordingClient()
    config = _make_config(planning_max_tokens_step1=0)

    answer, tokens, _ = generate_completion(
        system_prompt="sys",
        task="Compute 2 + 2.",
        client=client,
        model="test-model",
        cepo_config=config,
    )

    assert answer == "response-3"
    assert tokens == 30
    assert len(client.calls) == 3
    observed = [
        (call["max_tokens"], call["temperature"])
        for call in client.calls
    ]
    assert observed == [
        (1002, 0.25),
        (1003, 0.1),
        (1004, 0.0),
    ]
