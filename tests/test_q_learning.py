"""Q-learning update and action choice from the Unit 2 notebook (offline).

The functions are loaded from the notebook's code cells (with ast) and run against a tiny fake environment,
so the tested code is the committed notebook code and Gymnasium is not needed.
"""
import ast
import json
import types
from pathlib import Path

import numpy as np
import pytest

NOTEBOOK = Path(__file__).resolve().parent.parent / "units/unit2-q-learning/q_learning.ipynb"
NAMES = ["greedy_policy", "epsilon_gredy_policy", "train"]  # names as spelled in the notebook


class FakeEnv:
    """Plays back a fixed list of (new_state, reward, terminated) and records the actions it receives."""

    def __init__(self, steps=(), sampled=2):
        self.steps, self.actions, self.todo = list(steps), [], []
        self.action_space = types.SimpleNamespace(sample=lambda: sampled)

    def reset(self):
        self.todo = list(self.steps)
        return 0, {}

    def step(self, action):
        self.actions.append(int(action))
        new_state, reward, terminated = self.todo.pop(0)
        return new_state, reward, terminated, False, {}


def notebook_functions(draw=1.0, **globals_):
    """The three notebook functions, with `draw` as the value random.uniform returns."""
    found = []
    for cell in json.loads(NOTEBOOK.read_text())["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and any(f"def {n}(" in source for n in NAMES):
            found += [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in NAMES]
    assert sorted(n.name for n in found) == sorted(NAMES), "each function must be defined exactly once"
    namespace = dict(np=np, random=types.SimpleNamespace(uniform=lambda a, b: draw), tqdm=lambda x: x, **globals_)
    exec(compile(ast.Module(body=found, type_ignores=[]), NOTEBOOK.name, "exec"), namespace)
    return namespace


def run_training(q, env, episodes=1, max_steps=10, lr=0.5, gamma=0.9, min_eps=0.0, max_eps=0.0, decay=0.0, ns=None):
    # draw=1.0 is above every epsilon below 1, so these runs act greedily
    ns = ns or notebook_functions(env=env, learning_rate=lr, gamma=gamma)
    return ns["train"](episodes, min_eps, max_eps, decay, env, max_steps, q)


# ---------------------------------------------------------------- update rule

def test_one_update_follows_the_formula():
    q = np.array([[0.0, 1.0, 0.0], [0.5, 4.0, 0.0]])
    before = q.copy()
    env = FakeEnv([(1, 2.0, False)])
    new = run_training(q, env, max_steps=1)
    assert env.actions == [1]
    # Q(0,1) + 0.5 * (2 + 0.9 * max Q(1, .) - Q(0,1)) = 1 + 0.5 * (2 + 3.6 - 1)
    assert new[0, 1] == pytest.approx(3.3)
    before[0, 1] = new[0, 1]
    np.testing.assert_array_equal(new, before)


def test_second_update_starts_from_the_new_state():
    q = np.zeros((3, 2))
    q[1, 1] = 1.0
    env = FakeEnv([(1, 0.0, False), (2, 10.0, False)])
    new = run_training(q, env, max_steps=2)
    assert env.actions == [0, 1]
    assert new[0, 0] == pytest.approx(0.5 * (0.0 + 0.9 * 1.0))       # bootstraps from state 1
    assert new[1, 1] == pytest.approx(1.0 + 0.5 * (10.0 - 1.0))      # state 2 is all zeros


def test_terminal_step_ends_the_episode():
    q = np.zeros((2, 2))
    env = FakeEnv([(1, 1.0, True), (0, 99.0, False)])
    new = run_training(q, env, max_steps=5)
    assert env.actions == [0]
    assert new[0, 0] == pytest.approx(0.5)  # target is the reward alone, the terminal row is zero
    assert new.sum() == pytest.approx(0.5)


def test_epsilon_decays_per_episode():
    env = FakeEnv([(1, 0.0, True)])
    ns = notebook_functions(env=env, learning_rate=0.5, gamma=0.9)
    seen = []
    ns["epsilon_gredy_policy"] = lambda q, state, epsilon: seen.append(epsilon) or 0
    run_training(np.zeros((2, 3)), env, episodes=3, min_eps=0.05, max_eps=1.0, decay=0.5, ns=ns)
    assert seen == pytest.approx([0.05 + 0.95 * np.exp(-0.5 * episode) for episode in range(3)])
    assert seen[0] == 1.0


# ---------------------------------------------------------------- action choice

def test_greedy_takes_the_best_action_of_that_state():
    q = np.array([[9.0, 0.0, 0.0], [0.0, -1.0, 2.0], [0.0, 7.0, 0.0]])
    greedy = notebook_functions()["greedy_policy"]
    assert [greedy(q, s) for s in range(3)] == [0, 2, 1]


def test_greedy_tie_takes_the_first_action():
    greedy = notebook_functions()["greedy_policy"]
    assert greedy(np.array([[1.0, 3.0, 3.0]]), 0) == 1
    assert greedy(np.zeros((1, 4)), 0) == 0


@pytest.mark.parametrize("draw, epsilon, explores", [
    pytest.param(0.31, 0.3, False, id="above epsilon"),
    pytest.param(0.29, 0.3, True, id="below epsilon"),
    pytest.param(0.30, 0.3, True, id="equal to epsilon"),
    pytest.param(0.001, 0.0, False, id="epsilon 0 is greedy"),
    pytest.param(0.999, 1.0, True, id="epsilon 1 explores"),
])
def test_epsilon_greedy(draw, epsilon, explores):
    env = FakeEnv(sampled=2)  # a random action that differs from the greedy one (1)
    policy = notebook_functions(draw=draw, env=env)["epsilon_gredy_policy"]
    assert policy(np.array([[0.0, 5.0, 0.0]]), 0, epsilon) == (2 if explores else 1)
