from types import SimpleNamespace

from optillm.plugins import executecode_plugin


def _fake_response(content: str, tokens: int = 5):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
        usage=SimpleNamespace(completion_tokens=tokens),
    )


def test_run_executes_request_code_block(monkeypatch):
    executed = []
    sent_messages = []

    def fake_execute(code: str) -> str:
        executed.append(code)
        return "4"

    def fake_create(**kwargs):
        sent_messages.append(kwargs["messages"])
        return _fake_response("The output is 4", tokens=7)

    monkeypatch.setattr(executecode_plugin, "execute_code", fake_execute)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))

    prompt = "Please run this code:\n```python\nprint(2 + 2)\n```"
    answer, tokens = executecode_plugin.run("You are helpful.", prompt, client, "test-model")

    assert executed == ["print(2 + 2)"]
    assert answer == "The output is 4"
    assert tokens == 7
    user_msg = sent_messages[0][1]["content"]
    assert user_msg.startswith("Query: Please run this code:\nCode:\n```python\nprint(2 + 2)\n```\nOutput:\n4")


def test_run_ignores_execution_keywords_inside_code_block(monkeypatch):
    executed = []
    sent_messages = []

    def fake_execute(code: str) -> str:
        executed.append(code)
        return "should not run"

    def fake_create(**kwargs):
        sent_messages.append(kwargs["messages"])
        return _fake_response("It assigns 2 to result.", tokens=6)

    monkeypatch.setattr(executecode_plugin, "execute_code", fake_execute)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))

    prompt = "Explain this snippet:\n```python\nresult = 1 + 1\n```"
    answer, tokens = executecode_plugin.run("You are helpful.", prompt, client, "test-model")

    assert executed == []
    assert answer == "It assigns 2 to result."
    assert tokens == 6
    assert sent_messages[0][1]["content"] == prompt


def test_run_handles_two_character_code_block(monkeypatch):
    executed = []

    def fake_execute(code: str) -> str:
        executed.append(code)
        return "42"

    def fake_create(**kwargs):
        return _fake_response("42", tokens=3)

    monkeypatch.setattr(executecode_plugin, "execute_code", fake_execute)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))

    prompt = "Please run:\n```python\n42\n```"
    answer, tokens = executecode_plugin.run("You are helpful.", prompt, client, "test-model")

    assert executed == ["42"]
    assert answer == "42"
    assert tokens == 3
