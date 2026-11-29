"""Model card text for the course agents (SB3, Q-learning, REINFORCE, own PPO, Sample Factory).

Only the text is written here. The YAML header (library_name, tags, model-index) is kept exactly as it is on the Hub:
see `build` in update_model_cards.py. Every number is copied from the file named next to it.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OWNER = "elliemci"
GITHUB = "https://github.com/elliemci/deep-rl"
HF = f"https://huggingface.co/{OWNER}"
MESSAGE = "Model card: task, results with sources, training config, media, usage, links"


def link(repo, name, rev="main"):
    return f"[`{name}`]({HF}/{repo}/blob/{rev}/{name})"


def table(head, rows):
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in row) + " |" for row in lines)


def card(repo, title, unit, task, algorithm, results, training, usage, expect, env, video="replay.mp4", intro=""):
    body = f"""
# {title}

{intro}<video controls autoplay loop muted width="480" src="{HF}/{repo}/resolve/main/{video}"></video>

![replay](replay.gif)

## Task

{task}

## Algorithm

{algorithm}

## Results

{results}

## Training

{training}

## Usage

{usage}

## Code

[GitHub: units/{unit}]({GITHUB}/tree/main/units/{unit})
"""
    return dict(keep_header=True, body=body, expect=expect, env=env, unit=unit, video=video, message=MESSAGE,
                files={"replay.gif": ROOT / f"assets/gifs/{repo}.gif"})


def course(n):
    return f"[Unit {n}](https://huggingface.co/learn/deep-rl-course/unit{n}/introduction) of the Hugging Face Deep RL Course"


def notebook(unit, name):
    return f"[notebook]({GITHUB}/blob/main/units/{unit}/{name}.ipynb)"


CARDS = {}

# ---------------------------------------------------------------- Stable-Baselines3: PPO on LunarLander

U1 = "unit1-ppo-lunarlander"
for repo, result, expect, nb, versions, video in (
    ("ppo-LunarLander-v2", "273.36 ± 16.71", "273.36 +/- 16.71", "lunarlander",
     "Gymnasium 1.2.1, PyTorch 2.8.0, Python 3.12.12", "replay.mp4"),
    ("ppo-LunarLander-v3", "250.71 ± 18.42", "250.71 +/- 18.42", "lunarlander_ppoipynb",
     "Gymnasium 1.2.0, PyTorch 2.8.0, Python 3.12.11", "ppo-lunarlander-step_0_500.mp4"),
):
    note = "" if repo.endswith("v3") else 'The environment is **LunarLander-v3**; "v2" in the repo name is only a name.\n\n'
    CARDS[repo] = card(
        repo, "**PPO** agent playing **LunarLander-v3**", U1, intro=note, env="LunarLander-v3", video=video, expect=expect,
        task=f"Land the lunar module between the flags (`LunarLander-v3`, Gymnasium, discrete actions). {course(1)}.",
        algorithm="Proximal Policy Optimization (PPO) from Stable-Baselines3 with `MlpPolicy`.",
        results=table(["mean reward ± std", "episodes", "actions", "source"],
                      [[result, 10, "deterministic", link(repo, "results.json")]]),
        training=table(["setting", "value"], [
            ["Timesteps", "1,015,808 (1,000,000 requested)"], ["Parallel environments", 16],
            ["Steps per rollout / batch size / epochs", "1024 / 64 / 4"], ["Learning rate", "3e-4"],
            ["Gamma / GAE lambda", "0.999 / 0.98"], ["Clip range", 0.2], ["Entropy / value coefficient", "0.01 / 0.5"],
            ["Max gradient norm", 0.5], ["Versions", f"Stable-Baselines3 2.7.0, {versions}"],
        ]) + f"\n\nSources: the `data` and `system_info.txt` files inside `{repo}.zip`; {notebook(U1, nb)}.",
        usage=f'''Needs `pip install stable-baselines3 huggingface_sb3 "gymnasium[box2d]"`.

```python
import gymnasium as gym
from huggingface_sb3 import load_from_hub
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

model = PPO.load(load_from_hub("{OWNER}/{repo}", "{repo}.zip"))
env = Monitor(gym.make("LunarLander-v3"))
print(evaluate_policy(model, env, n_eval_episodes=10, deterministic=True))
```''')

# ---------------------------------------------------------------- Stable-Baselines3: A2C on panda-gym

U6 = "unit6-a2c-robotics"
EVAL100 = f"[`eval_results_100ep.json`]({GITHUB}/blob/main/units/{U6}/results/eval_results_100ep.json)"
PANDA = {
    "a2c-PandaReachDense-v3": dict(
        env="PandaReachDense-v3", expect="-0.22 +/- 0.14",
        task="Move the end of a Franka Panda arm to a target position (`PandaReachDense-v3`, panda-gym). The reward is dense.",
        head=["mean reward ± std", "episodes", "actions", "source"],
        rows=[["-0.22 ± 0.14", 10, "deterministic", link("a2c-PandaReachDense-v3", "results.json")]], note=""),
    "a2c-PandaPickAndPlace-v3": dict(
        env="PandaPickAndPlace-v3", expect="-50.00 +/- 0.00",
        task="Pick up a cube with a Franka Panda arm and place it at a goal (`PandaPickAndPlace-v3`, panda-gym). "
             "The reward is sparse.",
        head=["mean reward ± std", "success", "episodes", "source"],
        rows=[["-50.00 ± 0.00 (upload check)", "not recorded", 10, link("a2c-PandaPickAndPlace-v3", "results.json")],
              ["-48.50 ± 8.53 (later evaluation)", "3%", 100, EVAL100]],
        note="\n\n**This agent did not learn the task.** A later agent trained with TQC + HER reaches a higher success rate on it: "
             f"[tqc-PandaPickAndPlace-v3]({HF}/tqc-PandaPickAndPlace-v3)."),
}
for repo, p in PANDA.items():
    env = p["env"]
    CARDS[repo] = card(
        repo, f"**A2C** agent playing **{env}**", U6, env=env, expect=p["expect"],
        task=f"{p['task']} {course(6)}.",
        algorithm="Advantage actor-critic (A2C) from Stable-Baselines3 with `MultiInputPolicy`, and observations and rewards "
                  "normalised by `VecNormalize`.",
        results=table(p["head"], p["rows"]) + p["note"],
        training=table(["setting", "value"], [
            ["Timesteps", "two runs of 500,000 (the second reloads the model and statistics)"],
            ["Parallel environments", 4], ["Steps per update", 5], ["Learning rate", "7e-4"],
            ["Gamma / GAE lambda", "0.99 / 1.0"], ["Entropy / value coefficient", "0.0 / 0.5"], ["Max gradient norm", 0.5],
            ["Observation / reward normalisation", "on, observations clipped at 10"],
            ["Versions", "Stable-Baselines3 2.7.0, Gymnasium 1.2.1, PyTorch 2.8.0, Python 3.12.11; panda-gym not recorded"],
        ]) + f"\n\nSources: the `data` and `system_info.txt` files inside `{repo}.zip`, and the "
             f"{notebook(U6, 'a2c_robot_training')} (number of runs, normalisation).",
        usage=f'''Needs `pip install stable-baselines3 huggingface_sb3 panda-gym`.

```python
import gymnasium as gym
import panda_gym
from huggingface_sb3 import load_from_hub
from stable_baselines3 import A2C
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

repo = "{OWNER}/{repo}"
env = DummyVecEnv([lambda: gym.make("{env}")])
env = VecNormalize.load(load_from_hub(repo, "vec_normalize.pkl"), env)  # a pickle: only load files you trust
env.training, env.norm_reward = False, False
model = A2C.load(load_from_hub(repo, "{repo}.zip"))
print(evaluate_policy(model, env, n_eval_episodes=10, deterministic=True))
```''')

# ---------------------------------------------------------------- Stable-Baselines3 / RL Zoo: DQN

repo, U3, env = "dqn-SpaceInvadersNoFrameskip-v4", "unit3-dqn-atari", "SpaceInvadersNoFrameskip-v4"
CARDS[repo] = card(
    repo, f"**DQN** agent playing **{env}**", U3, env=env, expect="986.50 +/- 474.08",
    task=f"Play Atari Space Invaders from screen pixels (`{env}`). {course(3)}.",
    algorithm="Deep Q-Network (DQN) from Stable-Baselines3, trained with the "
              "[RL Zoo](https://github.com/DLR-RM/rl-baselines3-zoo): `CnnPolicy`, `AtariWrapper`, 4 stacked frames.",
    results=table(["mean reward ± std", "episodes", "actions", "source"],
                  [["986.50 ± 474.08", 10, "not deterministic", link(repo, "results.json")]]),
    training=f"""Configured for 10,000,000 steps ({link(repo, "config.yml")}). The published weights are the best model of the run,
saved at **3,750,000 steps** (the `data` file inside `{repo}.zip`); the evaluation log runs to 4,300,000 steps
({link(repo, "train_eval_metrics.zip")}).

""" + table(["setting", "value"], [
        ["Buffer size / batch size", "100,000 / 32"], ["Learning rate", "1e-4"], ["Learning starts", "100,000 steps"],
        ["Target update interval", "1,000"], ["Train frequency / gradient steps", "4 / 1"],
        ["Exploration", "fraction 0.1, final epsilon 0.01"],
        ["Versions", "Stable-Baselines3 2.7.0, Gymnasium 1.2.1, PyTorch 2.8.0, Python 3.12.12; rl_zoo3 not recorded"],
    ]) + f"\n\nSources: {link(repo, 'config.yml')} and the `system_info.txt` file inside the zip.",
    usage=f'''Needs `pip install rl_zoo3 "gymnasium[atari]" ale-py`.

```bash
python -m rl_zoo3.load_from_hub --algo dqn --env {env} -orga {OWNER} -f logs/
python -m rl_zoo3.enjoy --algo dqn --env {env} -f logs/
```

To train with the RL Zoo's default settings for this game:

```bash
python -m rl_zoo3.train --algo dqn --env {env} -f logs/
```''')

# ---------------------------------------------------------------- tabular Q-learning

U2 = "unit2-q-learning"
Q = {
    "q-FrozenLake-v1-4x4-noSlippery": dict(
        env="FrozenLake-v1", title="**Q-learning** agent playing **FrozenLake-v1** (4x4, not slippery)",
        expect="1.00 +/- 0.00", result="1.00 ± 0.00", size="16 states × 4 actions", episodes="10,000", seeds="",
        task="Cross the frozen lake to the goal without falling into a hole (`FrozenLake-v1`, 4x4 map, `is_slippery=False`).",
        make='gym.make(model["env_id"], map_name=model["map_name"], is_slippery=model["slippery"])',
        seed="0", comment=""),
    "q-Taxi-v3-noRainy": dict(
        env="Taxi-v3", title="**Q-learning** agent playing **Taxi-v3** (not rainy)",
        expect="7.56 +/- 2.71", result="7.56 ± 2.71", size="500 states × 6 actions", episodes="25,000",
        seeds=", fixed evaluation seeds",
        task="Pick up a passenger and drop them at the destination (`Taxi-v3`, with rain and fickle passengers switched off).",
        make='gym.make(model["env_id"], is_rainy=False, fickle_passenger=False)',
        seed='model["eval_seed"][0]', comment="  # these two options need a recent Gymnasium"),
}
for repo, q in Q.items():
    CARDS[repo] = card(
        repo, q["title"], U2, env=q["env"], expect=q["expect"],
        task=f"{q['task']} {course(2)}.",
        algorithm=f"Tabular Q-learning ({q['size']}), epsilon-greedy during training and greedy during evaluation.",
        results=table(["mean reward ± std", "episodes", "source"],
                      [[q["result"], "100" + q["seeds"],
                        f"mean: {link(repo, 'results.json')}; ± from this card's metadata"]]),
        training=table(["setting", "value"], [
            ["Training episodes", q["episodes"]], ["Max steps per episode", 99], ["Learning rate", 0.7], ["Gamma", 0.95],
            ["Epsilon", "1.0 down to 0.05"], ["Decay rate", 0.0005], ["Library versions", "not recorded"],
        ]) + f"\n\nSource: {link(repo, 'q-learning.pkl')}.",
        usage=f'''Needs `pip install gymnasium numpy huggingface_hub`.

```python
import pickle
import gymnasium as gym
import numpy as np
from huggingface_hub import hf_hub_download

with open(hf_hub_download("{OWNER}/{repo}", "q-learning.pkl"), "rb") as f:
    model = pickle.load(f)  # unpickling can run code: only load files you trust
env = {q["make"]}{q["comment"]}
state, _ = env.reset(seed={q["seed"]})
total = 0
for _ in range(model["max_steps"]):
    state, reward, terminated, truncated, _ = env.step(int(np.argmax(model["qtable"][state])))
    total += reward
    if terminated or truncated:
        break
print(total)
```''')

# ---------------------------------------------------------------- REINFORCE

U4 = "unit4-reinforce"


def policy_usage(repo, layers, forward, rest):
    return f'''`model.pt` is the whole pickled `Policy` object, so the class must be defined (under `__main__`) before loading.
Needs `pip install torch gymnasium huggingface_hub`.

```python
import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download


class Policy(nn.Module):
    def __init__(self, s_size, a_size, h_size):
        super().__init__()
{layers}

    def forward(self, x):
{forward}


# weights_only=False runs pickled code: only load files you trust
path = hf_hub_download("{OWNER}/{repo}", "model.pt")
policy = torch.load(path, map_location="cpu", weights_only=False)
policy.eval(){chr(10) + rest if rest else ""}
```'''


ROLLOUT = '''env = gym.make("{env}")
obs, _ = env.reset(seed=0)
done, total = False, 0.0
while not done:
    with torch.no_grad():
        probs = policy(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
    action = torch.distributions.Categorical(probs).sample().item()  # sampled, as in the evaluation
    obs, reward, terminated, truncated, _ = env.step(action)
    total += reward
    done = terminated or truncated
print(total)'''

REINFORCE = {
    "Reinforce-CartPole": dict(
        env="CartPole-v1", expect="500.00 +/- 0.00", result="500.00 ± 0.00", episodes=50, layers_n="two",
        task="Keep the pole balanced on the cart (`CartPole-v1`).",
        rows=[["Hidden size", 64], ["Training episodes", "1,500"], ["Max steps per episode", 500], ["Gamma", 0.99],
              ["Learning rate", 0.001], ["State / action size", "4 / 2"]],
        note="",
        layers="""        self.fc1 = nn.Linear(s_size, h_size)
        self.fc2 = nn.Linear(h_size, a_size)""",
        forward="        return F.softmax(self.fc2(F.relu(self.fc1(x))), dim=1)"),
    "Reinforce-PixelCopter": dict(
        env="Pixelcopter-PLE-v0", expect="46.50 +/- 41.02", result="46.50 ± 41.02", episodes=10, layers_n="three",
        task="Fly the copter through the cavern without hitting the walls or blocks (`Pixelcopter-PLE-v0`, "
             "from the PyGame Learning Environment).",
        rows=[["Hidden size", "64 (second layer 128)"], ["Training episodes", "10,000"],
              ["Max steps per episode", "10,000 requested; the environment is registered with a 1,000-step limit"],
              ["Gamma", 0.99], ["Learning rate", 0.0001], ["State / action size", "7 / 2"]],
        note=f" The step limit comes from the {notebook(U4, 'reinforce_agent')}.",
        layers="""        self.fc1 = nn.Linear(s_size, h_size)
        self.fc2 = nn.Linear(h_size, h_size * 2)
        self.fc3 = nn.Linear(h_size * 2, a_size)""",
        forward="""        x = F.relu(self.fc2(F.relu(self.fc1(x))))
        return F.softmax(self.fc3(x), dim=1)"""),
}
for repo, r in REINFORCE.items():
    env = r["env"]
    if env == "CartPole-v1":
        usage = policy_usage(repo, r["layers"], r["forward"], ROLLOUT.format(env=env))
    else:
        usage = policy_usage(repo, r["layers"], r["forward"], "") + (
            f"\n\n`{env}` is not a built-in environment: run the `PixelcopterEnv` wrapper and `register` cells of the\n"
            f"{notebook(U4, 'reinforce_agent')} first (they need `ple`), then roll out the policy with sampled actions.")
    CARDS[repo] = card(
        repo, f"**REINFORCE** agent playing **{env}**", U4, env=env, expect=r["expect"],
        task=f"{r['task']} {course(4)}.",
        algorithm=f"REINFORCE (Monte Carlo policy gradient) with a {r['layers_n']}-layer PyTorch policy network.",
        results=table(["mean reward ± std", "episodes", "source"],
                      [[r["result"], r["episodes"], f"mean: {link(repo, 'results.json')}; ± from this card's metadata"]]),
        training=table(["setting", "value"], r["rows"] + [["Library versions", "not recorded"]])
        + f"\n\nSource: {link(repo, 'hyperparameters.json')}.{r['note']}",
        usage=usage)

# ---------------------------------------------------------------- my PPO implementation

U8A = "unit8a-ppo-from-scratch"


def ppo_usage(repo):
    return f'''`model.pt` is a PyTorch `state_dict` for the actor-critic network below.
Needs `pip install torch "gymnasium[box2d]" huggingface_hub`.

```python
import gymnasium as gym
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download


class Agent(nn.Module):
    def __init__(self, obs_dim=8, n_actions=4):
        super().__init__()
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, n_actions))


agent = Agent()
path = hf_hub_download("{OWNER}/{repo}", "model.pt")
agent.load_state_dict(torch.load(path, map_location="cpu"))
agent.eval()

env = gym.make("LunarLander-v3")
obs, _ = env.reset(seed=0)
done, total = False, 0.0
while not done:
    with torch.no_grad():
        action = agent.actor(torch.tensor(obs, dtype=torch.float32)).argmax().item()
    obs, reward, terminated, truncated, _ = env.step(action)
    total += reward
    done = terminated or truncated
print("episode return:", total)
```'''


PPO_ALGO = ("Proximal Policy Optimization written in PyTorch following the "
            "[CleanRL](https://docs.cleanrl.dev/rl-algorithms/ppo/) `ppo.py` design: generalized advantage estimation, "
            "clipped policy and value losses, and a separate actor and critic, each with two hidden layers of 64 Tanh units.")
PPO_TASK = f"Land the lunar module between the flags (`LunarLander-v3`, Gymnasium, discrete actions). {course(8)}, part 1."

repo = "ppo-LunarLander-v1"
OLD = f"[an earlier version of this card]({HF}/{repo}/blob/e20097f/README.md)"
CARDS[repo] = card(
    repo, "**PPO** agent (my own implementation) playing **LunarLander-v3**", U8A, env="LunarLander-v3",
    intro='The environment is **LunarLander-v3**; "v1" in the repo name is only a name.\n\n', expect="239.42 +/- 31.53",
    task=PPO_TASK, algorithm=PPO_ALGO + " Orthogonal initialisation.",
    results=table(["evaluation", "episodes", "mean reward ± std", "source"], [
        ["**greedy actions (most likely action), reported result**", 100, "**239.42 ± 31.53**", link(repo, "results.json")],
        ["sampled actions (stochastic policy)", 10, "158.03 ± 22.29", OLD],
    ]) + """

- LunarLander is usually considered solved at a mean reward of 200 or more. The mean minus one standard deviation is
  about 208.
- The agent was trained with sampled actions, but evaluating with the most likely action (as Stable-Baselines3's
  `evaluate_policy` does by default) scores much higher, because sampling adds random mistakes. The replay video uses
  greedy actions.
- The numbers have not been verified by a third party (`verified: false`), and they vary a little with the
  evaluation episodes, so expect a few points either way.
- This is a single training run with a single seed, so the result may not repeat exactly with other seeds.
- The model was trained and evaluated on `LunarLander-v3`. It will not transfer to other environments.""",
    training="One run of 4,000,000 timesteps (seed 1) on a Colab T4 runtime, at about 2,500 steps per second.\n\n"
    + table(["setting", "value"], [
        ["Parallel environments", 8], ["Steps per rollout", "1024 (batch of 8,192)"],
        ["Mini-batches / update epochs", "32 (size 256) / 4"], ["Learning rate", "2.5e-4, linearly annealed to 0"],
        ["Gamma / GAE lambda", "0.999 / 0.98"], ["Clip coefficient", "0.2 (clipped value loss)"],
        ["Entropy / value-loss coefficients", "0.01 / 0.5"], ["Max gradient norm", 0.5], ["Advantage normalisation", "on"],
        ["Library versions", "not recorded"],
    ]) + f"""

Command that produced the weights:

```bash
python ppo.py --env-id="LunarLander-v3" --total-timesteps=4000000 --num-envs=8 --num-steps=1024 \\
  --num-minibatches=32 --update-epochs=4 --gamma=0.999 --gae-lambda=0.98 --ent-coef=0.01
```

Source: {OLD}. TensorBoard logs are in the `logs/` folder. The training-reward curve is not available for these runs: a bug
in my episode-return logging meant only the loss and speed metrics were written. The bug is fixed for later runs.""",
    usage=ppo_usage(repo))

repo = "ppo-LunarLander-v2-cleanRL"
CARDS[repo] = card(
    repo, "**PPO** agent (my own implementation) playing **LunarLander-v3**", U8A, env="LunarLander-v3",
    intro='The environment is **LunarLander-v3**; "v2" in the repo name is only a name.\n\n', expect="4.57 +/- 117.24",
    task=PPO_TASK, algorithm=PPO_ALGO,
    results=table(["mean reward ± std", "episodes", "source"], [["4.57 ± 117.24", 10, link(repo, "results.json")]])
    + f"\n\nThis early run did not learn to land reliably. A later 4,000,000-step run is "
      f"[ppo-LunarLander-v1]({HF}/ppo-LunarLander-v1) (evaluated with a different protocol).",
    training=table(["setting", "value"], [
        ["Timesteps / seed", "1,000,000 / 1"], ["Environments × steps per rollout", "4 × 128 (batch of 512)"],
        ["Mini-batches / update epochs", "4 / 4"], ["Learning rate", "2.5e-4, annealed"],
        ["Gamma / GAE lambda", "0.99 / 0.95"], ["Clip coefficient", "0.2 (clipped value loss)"],
        ["Entropy / value-loss coefficients", "0.01 / 0.5"], ["Max gradient norm", 0.5], ["Advantage normalisation", "on"],
        ["Library versions", "not recorded"],
    ]) + f"\n\nSource: [an earlier version of this card]({HF}/{repo}/blob/9a96469b6156144fdd3f9fc36c2f6cf375f586f2/README.md).",
    usage=ppo_usage(repo))

# ---------------------------------------------------------------- Sample Factory

U8B = "unit8b-sample-factory-vizdoom"
VIZ = notebook(U8B, "vizDoom")
SF = {
    "doom_health_gathering_supreme": dict(
        env="doom_health_gathering_supreme", expect="13.81 +/- 4.52", sf="Sample Factory",
        task="Survive on an acid floor by collecting health packs (VizDoom Health Gathering Supreme).",
        results=[["13.81 ± 4.52", "not recorded", "this card's metadata"]],
        after="",
        steps="5,000,000 environment steps configured (the first run requested 4,000,000 and was resumed); "
              "5,005,312 frames reached"),
    "deadly_corridor_experiment": dict(
        env="doom_deadly_corridor", expect="8.92 +/- 7.43", sf="Sample Factory 2.1.1",
        task="Fight down a corridor and reach the goal (VizDoom `doom_deadly_corridor`), a scenario the course suggests trying.",
        results=[["8.92 ± 7.43", 10, f"this card's metadata; mean and episode count also in the {VIZ} output"]],
        after=f"\n\nEvaluated checkpoint: 4,218,880 frames ({VIZ} output).",
        steps="5,000,000 environment steps configured"),
}
for repo, d in SF.items():
    env = d["env"]
    frames = f" and {link(repo, 'sf_log.txt')} (frames reached)" if "reached" in d["steps"] else ""
    CARDS[repo] = card(
        repo, f"**APPO** agent playing **{env}**", U8B, env=env, expect=d["expect"],
        task=f"{d['task']} {course(8)}, part 2.",
        algorithm=f"Asynchronous PPO (APPO) with [{d['sf']}](https://www.samplefactory.dev): a convolutional encoder and a GRU.",
        results=table(["mean reward ± std", "episodes", "source"], d["results"]) + d["after"],
        training=table(["setting", "value"], [
            ["Steps", d["steps"]], ["Workers × environments per worker", "8 × 4"], ["Batch size", 1024],
            ["Rollout / recurrence", "32 / 32"], ["Learning rate", "1e-4 (constant)"], ["Gamma / GAE lambda", "0.99 / 0.95"],
            ["PPO clip ratio", 0.1], ["Entropy / value-loss coefficient", "0.001 / 0.5"], ["Max gradient norm", 4.0],
            ["Frame skip", 4],
        ]) + f"\n\n{'Sources' if frames else 'Source'}: {link(repo, 'config.json')} (the number of workers is the one in its `cli_args`){frames}.",
        usage=f'''Needs Linux with `pip install sample-factory vizdoom`.

```bash
python -m sample_factory.huggingface.load_from_hub -r {OWNER}/{repo} -d ./train_dir
python -m sf_examples.vizdoom.enjoy_vizdoom --algo=APPO --env={env} --train_dir=./train_dir --experiment={repo}
```

With PyTorch 2.6 or newer, loading the checkpoint needs `weights_only=False` (see the patch in the {VIZ}; only for files
you trust).''')
