---
library_name: pytorch
tags:
- LunarLander-v2   # tag the course certification app searches for; the agent itself is trained on LunarLander-v3
- LunarLander-v3
- ppo
- deep-reinforcement-learning
- reinforcement-learning
- custom-implementation
- cleanrl
- deep-rl-course
model-index:
- name: PPO
  results:
  - task:
      type: reinforcement-learning
      name: reinforcement-learning
    dataset:
      name: LunarLander-v3
      type: LunarLander-v3
    metrics:
    - type: mean_reward
      value: 239.42 +/- 31.53
      name: mean_reward
      verified: false
---

# **PPO** agent (my own implementation) playing **LunarLander-v3**

The environment is **LunarLander-v3**; "v1" in the repo name is only a name.

<video controls autoplay loop muted width="480" src="https://huggingface.co/elliemci/ppo-LunarLander-v1/resolve/main/replay.mp4"></video>

![replay](replay.gif)

## Task

Land the lunar module between the flags (`LunarLander-v3`, Gymnasium, discrete actions). [Unit 8](https://huggingface.co/learn/deep-rl-course/unit8/introduction) of the Hugging Face Deep RL Course, part 1.

## Algorithm

Proximal Policy Optimization written in PyTorch following the [CleanRL](https://docs.cleanrl.dev/rl-algorithms/ppo/) `ppo.py` design: generalized advantage estimation, clipped policy and value losses, and a separate actor and critic, each with two hidden layers of 64 Tanh units. Orthogonal initialisation.

## Results

| evaluation | episodes | mean reward ± std | source |
| --- | --- | --- | --- |
| **greedy actions (most likely action), reported result** | 100 | **239.42 ± 31.53** | [`results.json`](https://huggingface.co/elliemci/ppo-LunarLander-v1/blob/main/results.json) |
| sampled actions (stochastic policy) | 10 | 158.03 ± 22.29 | [an earlier version of this card](https://huggingface.co/elliemci/ppo-LunarLander-v1/blob/e20097f/README.md) |

- LunarLander is usually considered solved at a mean reward of 200 or more. The mean minus one standard deviation is
  about 208.
- The agent was trained with sampled actions, but evaluating with the most likely action (as Stable-Baselines3's
  `evaluate_policy` does by default) scores much higher, because sampling adds random mistakes. The replay video uses
  greedy actions.
- The numbers have not been verified by a third party (`verified: false`), and they vary a little with the
  evaluation episodes, so expect a few points either way.
- This is a single training run with a single seed, so the result may not repeat exactly with other seeds.
- The model was trained and evaluated on `LunarLander-v3`. It will not transfer to other environments.

## Training

One run of 4,000,000 timesteps (seed 1) on a Colab T4 runtime, at about 2,500 steps per second.

| setting | value |
| --- | --- |
| Parallel environments | 8 |
| Steps per rollout | 1024 (batch of 8,192) |
| Mini-batches / update epochs | 32 (size 256) / 4 |
| Learning rate | 2.5e-4, linearly annealed to 0 |
| Gamma / GAE lambda | 0.999 / 0.98 |
| Clip coefficient | 0.2 (clipped value loss) |
| Entropy / value-loss coefficients | 0.01 / 0.5 |
| Max gradient norm | 0.5 |
| Advantage normalisation | on |
| Library versions | not recorded |

Command that produced the weights:

```bash
python ppo.py --env-id="LunarLander-v3" --total-timesteps=4000000 --num-envs=8 --num-steps=1024 \
  --num-minibatches=32 --update-epochs=4 --gamma=0.999 --gae-lambda=0.98 --ent-coef=0.01
```

Source: [an earlier version of this card](https://huggingface.co/elliemci/ppo-LunarLander-v1/blob/e20097f/README.md). TensorBoard logs are in the `logs/` folder. The training-reward curve is not available for these runs: a bug
in my episode-return logging meant only the loss and speed metrics were written. The bug is fixed for later runs.

## Usage

`model.pt` is a PyTorch `state_dict` for the actor-critic network below.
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
path = hf_hub_download("elliemci/ppo-LunarLander-v1", "model.pt")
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
```

## Code

[GitHub: units/unit8a-ppo-from-scratch](https://github.com/elliemci/deep-rl/tree/main/units/unit8a-ppo-from-scratch)
