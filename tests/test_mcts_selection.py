"""Offline regression tests for selection through the MCTS search tree."""

from unittest.mock import Mock

import pytest

from optillm.mcts import MCTS, DialogueState, MCTSNode


def make_node(query, parent=None, visits=1, value=0.0):
    node = MCTSNode(DialogueState("system", [], query), parent=parent)
    node.visits = visits
    node.value = value
    if parent is not None:
        parent.children.append(node)
    return node


def test_selection_follows_uct_at_each_depth():
    mcts = MCTS(0, 0.2, None, "test-model")
    root = make_node("root", visits=10)
    preferred = make_node("preferred", root, visits=5, value=4.0)
    make_node("other", root, visits=5, value=1.0)
    make_node("visited", preferred, visits=5, value=4.0)
    unexplored = make_node("unexplored", preferred, visits=0)

    assert mcts.select(root) is unexplored


def test_selection_returns_leaf_unchanged():
    mcts = MCTS(0, 0.2, None, "test-model")
    leaf = make_node("leaf")

    assert mcts.select(leaf) is leaf


def test_search_expands_each_selected_leaf_once(monkeypatch):
    mcts = MCTS(0, 0.2, None, "test-model")
    initial_state = DialogueState("system", [], "question")
    generated_from = []

    def generate_actions(state):
        generated_from.append(state.current_query)
        return [state.current_query + " -> next"]

    monkeypatch.setattr(mcts, "generate_actions", generate_actions)
    monkeypatch.setattr(
        mcts, "apply_action", lambda state, action: DialogueState("system", [], action)
    )
    monkeypatch.setattr(mcts, "evaluate_state", Mock(return_value=0.5))

    mcts.search(initial_state, num_simulations=3)

    assert generated_from == ["question", "question -> next", "question -> next -> next"]
    assert mcts.root.visits == 3
    assert len(mcts.root.children[0].children) == 1


@pytest.mark.parametrize("simulations, best", [(2, "A"), (2, "B"), (3, "C")])
def test_search_returns_the_best_scored_of_equally_visited_answers(monkeypatch, simulations, best):
    """With two simulations, the default, two of the three answers are tried once each."""
    mcts = MCTS(0, 0.2, None, "test-model")
    scored = []

    def apply_action(state, action):
        history = state.conversation_history + [{"role": "assistant", "content": action}]
        return DialogueState("system", history, "next")

    def evaluate_state(state):
        answer = state.conversation_history[0]["content"]
        scored.append(answer)
        return 0.9 if answer == best else 0.1

    monkeypatch.setattr("optillm.mcts.random.choice", lambda options: options[0])
    monkeypatch.setattr(mcts, "generate_actions", lambda state: ["A", "B", "C"])
    monkeypatch.setattr(mcts, "apply_action", apply_action)
    monkeypatch.setattr(mcts, "evaluate_state", evaluate_state)

    state = mcts.search(DialogueState("system", [], "question"), num_simulations=simulations)

    assert scored == ["A", "B", "C"][:simulations]
    assert state.conversation_history[-1]["content"] == best


def test_search_still_prefers_the_most_visited_answer(monkeypatch):
    mcts = MCTS(0, 0.2, None, "test-model")
    mcts.root = make_node("root", visits=4)
    make_node("once", mcts.root, visits=1, value=0.9)
    often = make_node("often", mcts.root, visits=3, value=0.6)

    assert mcts.search(mcts.root.state, num_simulations=0) is often.state
