"""Offline regression tests for completion token accounting in z3_solver."""

from types import SimpleNamespace
from unittest.mock import patch

from optillm.z3_solver import Z3SymPySolverSystem


def _response(content: str, completion_tokens: int):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(completion_tokens=completion_tokens),
    )


class _ScriptedClient:
    def __init__(self, responses):
        self._iter = iter(responses)
        self.calls = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return next(self._iter)


SOLVER_ANALYSIS = """SOLVER_CAN_BE_APPLIED: True

SOLVER_FORMULATION:
```python
x = Int('x')
s = Solver()
s.add(x > 2)
print(s.check())
```
"""

MALICIOUS_ANALYSIS = """SOLVER_CAN_BE_APPLIED: True

SOLVER_FORMULATION:
```python
import os
os.system('id')
```
"""


def test_standard_fallback_accumulates_analysis_and_answer_tokens():
    client = _ScriptedClient([
        _response("SOLVER_CAN_BE_APPLIED: False", 11),
        _response("Direct answer.", 23),
    ])
    solver = Z3SymPySolverSystem("system", client, "test-model")

    answer, tokens = solver.process_query("What is 2 + 2?")

    assert answer == "Direct answer."
    assert tokens == 34


def test_solver_path_accumulates_tokens_across_fixup_and_synthesis():
    fixed_analysis = (
        "SOLVER_CAN_BE_APPLIED: True\n\n"
        "SOLVER_FORMULATION:\n```python\nprint('sat')\n```\n"
    )
    client = _ScriptedClient([
        _response(SOLVER_ANALYSIS, 17),
        _response(fixed_analysis, 13),
        _response("The constraint is satisfiable.", 29),
    ])
    solver = Z3SymPySolverSystem("system", client, "test-model")

    with patch.object(
        Z3SymPySolverSystem,
        "execute_solver_code",
        side_effect=["Error: simulated solver error", "sat"],
    ):
        answer, tokens = solver.process_query("Solve x > 2")

    assert answer == "The constraint is satisfiable."
    assert len(client.calls) == 3
    assert tokens == 59


def test_ast_rejection_fallback_accumulates_both_provider_calls():
    client = _ScriptedClient([
        _response(MALICIOUS_ANALYSIS, 17),
        _response("Safe direct answer.", 23),
    ])
    solver = Z3SymPySolverSystem("system", client, "test-model")

    answer, tokens = solver.process_query("Solve x > 2")

    assert answer == "Safe direct answer."
    assert len(client.calls) == 2
    assert tokens == 40


def test_tokens_are_isolated_per_instance():
    client1 = _ScriptedClient([
        _response("SOLVER_CAN_BE_APPLIED: False", 11),
        _response("First answer.", 19),
    ])
    client2 = _ScriptedClient([
        _response("SOLVER_CAN_BE_APPLIED: False", 7),
        _response("Second answer.", 13),
    ])

    solver1 = Z3SymPySolverSystem("system", client1, "test-model")
    solver2 = Z3SymPySolverSystem("system", client2, "test-model")

    _, tokens1 = solver1.process_query("q1")
    _, tokens2 = solver2.process_query("q2")

    assert tokens1 == 30
    assert tokens2 == 20
