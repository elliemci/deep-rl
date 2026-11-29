# Unit 1: PPO on LunarLander

Course material: the notebooks are adapted from the [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit1/introduction).

## Goal

Land a spacecraft on the landing pad in Gymnasium's `LunarLander-v3`.

## Algorithm

PPO (Proximal Policy Optimization) from [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3): an on-policy
actor-critic method that clips each policy update to keep it close to the previous policy.

## Preview

| ppo-LunarLander-v2 | ppo-LunarLander-v3 |
|---|---|
| ![ppo-LunarLander-v2 agent](../../assets/gifs/ppo-LunarLander-v2.gif) | ![ppo-LunarLander-v3 agent](../../assets/gifs/ppo-LunarLander-v3.gif) |

## Results

| model | environment | mean reward ± std | evaluation episodes | source |
|---|---|---|---|---|
| [elliemci/ppo-LunarLander-v2](https://huggingface.co/elliemci/ppo-LunarLander-v2) | LunarLander-v3 | 273.36 ± 16.71 | 10, deterministic | [results.json](https://huggingface.co/elliemci/ppo-LunarLander-v2/blob/main/results.json) |
| [elliemci/ppo-LunarLander-v3](https://huggingface.co/elliemci/ppo-LunarLander-v3) | LunarLander-v3 | 250.71 ± 18.42 | 10, deterministic | [results.json](https://huggingface.co/elliemci/ppo-LunarLander-v3/blob/main/results.json) |

Both repositories hold a model trained on `LunarLander-v3`; the `v2` in the first name is the repository name only.

Both saved models record the same settings: 1,015,808 timesteps, 16 environments, `n_steps` 1024, `batch_size` 64,
`n_epochs` 4, `gamma` 0.999, `gae_lambda` 0.98, `ent_coef` 0.01, learning rate 0.0003. Source: the `data` file in each saved model
([v2](https://huggingface.co/elliemci/ppo-LunarLander-v2/blob/main/ppo-LunarLander-v2/data), [v3](https://huggingface.co/elliemci/ppo-LunarLander-v3/blob/main/ppo-LunarLander-v3/data)).

My PPO from scratch on the same environment is in [Unit 8.1](../unit8a-ppo-from-scratch).

## How to run

| notebook | trains | open |
|---|---|---|
| [`lunarlander.ipynb`](lunarlander.ipynb) | `ppo-LunarLander-v2` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit1-ppo-lunarlander/lunarlander.ipynb) |
| [`lunarlander_ppoipynb.ipynb`](lunarlander_ppoipynb.ipynb) | `ppo-LunarLander-v3` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit1-ppo-lunarlander/lunarlander_ppoipynb.ipynb) |

Change the Google Drive `%cd` folder to your own, and change `repo_id` before running the cells that publish to the Hub.
