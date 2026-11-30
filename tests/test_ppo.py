"""GAE and the clipped policy loss of the PPO script from Unit 8.1 (offline, CPU).

Only the two functions are loaded from the source (with ast), so the script's other packages are not needed here.
"""
import ast
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

UNIT = Path(__file__).resolve().parent.parent / "units/unit8a-ppo-from-scratch"
SOURCE = (UNIT / "ppo.py").read_text()
TREE = ast.parse(SOURCE)


def load(*names):
    nodes = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert sorted(n.name for n in nodes) == sorted(names)
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "ppo.py", "exec"), namespace)
    return [namespace[n] for n in names]


compute_gae, clipped_pg_loss = load("compute_gae", "clipped_pg_loss")


def column(*x):
    return torch.tensor(x, dtype=torch.float64).reshape(-1, 1)  # (num_steps, 1 env)


def hand_case(dones=(0, 0, 0), next_done=0, gamma=0.9, lam=0.5):
    return compute_gae(column(1, 0, 2), column(0.5, 1.0, 1.5), column(*dones), column(2.0).reshape(1, 1),
                       torch.tensor([float(next_done)], dtype=torch.float64), gamma, lam)


def random_batch(num_steps, num_envs, seed=0):
    g = torch.Generator().manual_seed(seed)

    def normal(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float64)

    def flags(*shape):
        return (torch.rand(*shape, generator=g) < 0.15).double()

    return dict(rewards=normal(num_steps, num_envs), values=normal(num_steps, num_envs),
                dones=flags(num_steps, num_envs), next_value=normal(1, num_envs), next_done=flags(num_envs))


# ---------------------------------------------------------------- GAE, hand-computed

@pytest.mark.parametrize("dones, next_done, expected", [
    # delta = [1.4, 0.35, 2.3]; advantage[t] = delta[t] + 0.45 * advantage[t+1]
    pytest.param((0, 0, 0), 0, (2.02325, 1.385, 2.3), id="no episode end"),
    # dones[2]=1: the episode ended after the second transition, so nothing flows back into step 1
    pytest.param((0, 0, 1), 0, (0.95, -1.0, 2.3), id="done flag stored at the last step"),
    # next_done=1: the third transition ends the episode, so next_value is not used
    pytest.param((0, 0, 0), 1, (1.65875, 0.575, 0.5), id="last transition ends the episode"),
])
def test_gae_hand_computed(dones, next_done, expected):
    advantages = hand_case(dones, next_done)
    assert advantages.shape == (3, 1)
    assert advantages.flatten().tolist() == pytest.approx(expected, abs=1e-12)


def test_first_done_flag_has_no_effect():
    """dones[0] says the first observation starts an episode; nothing before it is in the batch."""
    assert torch.equal(hand_case((1, 0, 0)), hand_case((0, 0, 0)))


# ---------------------------------------------------------------- GAE, limits

def nonterminal_and_next_values(b):
    next_done = torch.cat([b["dones"][1:], b["next_done"].reshape(1, -1)])
    next_values = torch.cat([b["values"][1:], b["next_value"]])
    return 1.0 - next_done, next_values


def test_lambda_zero_is_the_td_error():
    b = random_batch(50, 3)
    alive, next_values = nonterminal_and_next_values(b)
    td = b["rewards"] + 0.9 * next_values * alive - b["values"]
    assert b["dones"].sum() > 0
    torch.testing.assert_close(compute_gae(**b, gamma=0.9, gae_lambda=0.0), td)


def test_lambda_one_is_return_minus_value():
    b = random_batch(50, 3)
    alive, _ = nonterminal_and_next_values(b)
    returns = torch.zeros_like(b["rewards"])
    for env in range(3):
        running = b["next_value"][0, env]
        for t in range(49, -1, -1):
            running = b["rewards"][t, env] + 0.9 * running * alive[t, env]
            returns[t, env] = running
    assert b["dones"].sum() > 0
    torch.testing.assert_close(compute_gae(**b, gamma=0.9, gae_lambda=1.0), returns - b["values"])


def test_inputs_are_not_modified():
    b = random_batch(20, 2)
    before = {k: v.clone() for k, v in b.items()}
    compute_gae(**b, gamma=0.99, gae_lambda=0.95)
    assert all(torch.equal(b[k], before[k]) for k in b)


# ---------------------------------------------------------------- shapes: 8 envs x 1024 steps

def test_shapes_for_a_full_batch():
    b = {k: v.float() for k, v in random_batch(1024, 8).items()}
    advantages = compute_gae(**b, gamma=0.999, gae_lambda=0.98)
    returns = advantages + b["values"]
    assert advantages.shape == returns.shape == (1024, 8)
    assert advantages.dtype == torch.float32 and torch.isfinite(advantages).all()
    assert advantages.reshape(-1).shape == (8192,)
    for env in range(8):  # environments do not influence each other
        alone = compute_gae(b["rewards"][:, [env]], b["values"][:, [env]], b["dones"][:, [env]],
                            b["next_value"][:, [env]], b["next_done"][[env]], gamma=0.999, gae_lambda=0.98)
        torch.testing.assert_close(advantages[:, [env]], alone)
    minibatch = advantages.reshape(-1)[:256]  # 8192 / 32 minibatches
    assert clipped_pg_loss(minibatch, torch.ones(256), 0.2).shape == ()


# ---------------------------------------------------------------- clipped policy loss, epsilon 0.2

CASES = [  # advantage, ratio, loss, d loss / d ratio
    (1.0, 0.5, -0.5, -1.0),   # below the range, advantage > 0: unclipped term, still pushes the ratio up
    (1.0, 1.0, -1.0, -1.0),
    (1.0, 1.5, -1.2, 0.0),    # above the range: clipped, no gradient
    (-1.0, 0.5, 0.8, 0.0),    # below the range, advantage < 0: clipped, no gradient
    (-1.0, 1.0, 1.0, 1.0),
    (-1.0, 1.5, 1.5, 1.0),    # above the range: unclipped term, still pushes the ratio down
]


@pytest.mark.parametrize("advantage, ratio, loss, grad", CASES)
def test_clipped_loss_value_and_gradient(advantage, ratio, loss, grad):
    r = torch.tensor([ratio], dtype=torch.float64, requires_grad=True)
    out = clipped_pg_loss(torch.tensor([advantage], dtype=torch.float64), r, 0.2)
    out.backward()
    assert out.item() == pytest.approx(loss)
    assert r.grad.item() == pytest.approx(grad)


def test_clipped_loss_is_the_batch_mean():
    advantages, ratios, losses, grads = (torch.tensor(x, dtype=torch.float64) for x in zip(*CASES))
    ratios.requires_grad_()
    out = clipped_pg_loss(advantages, ratios, 0.2)
    out.backward()
    assert out.item() == pytest.approx(losses.mean().item())
    torch.testing.assert_close(ratios.grad, grads / len(CASES))
    # numerical check of the same gradient (no ratio sits on a corner at 0.8 or 1.2)
    assert torch.autograd.gradcheck(lambda r: clipped_pg_loss(advantages, r, 0.2),
                                    ratios.detach().clone().requires_grad_())


# ---------------------------------------------------------------- the code that is actually run

def test_training_loop_calls_the_functions():
    main = next(n for n in TREE.body if isinstance(n, ast.If) and "__main__" in ast.unparse(n.test))
    calls = [ast.unparse(n) for n in ast.walk(main) if isinstance(n, ast.Call)]
    assert "compute_gae(rewards, values, dones, next_value, next_done, args.gamma, args.gae_lambda)" in calls
    assert "clipped_pg_loss(mb_advantages, ratio, args.clip_coef)" in calls


def code_only(tree):
    """The syntax tree without docstrings (comments are not part of it anyway)."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(node) is not None:
            node.body = node.body[1:]
    return ast.dump(tree)


def test_notebook_writes_the_same_program():
    """The notebook overwrites ppo.py from a %%writefile cell: same code (comments and docstrings may differ)."""
    cells = json.loads((UNIT / "ppo_implementation.ipynb").read_text())["cells"]
    [cell] = ["".join(c["source"]) for c in cells if "".join(c["source"]).startswith("%%writefile ppo.py")]
    assert code_only(ast.parse(cell.split("\n", 1)[1])) == code_only(ast.parse(SOURCE))
