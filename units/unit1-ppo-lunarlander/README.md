# Unit 1: PPO on LunarLander

Course material: the notebooks are adapted from the [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit1/introduction).

## Goal

Land a spacecraft on the landing pad in Gymnasium's `LunarLander-v3`.

## Algorithm

PPO (Proximal Policy Optimization) from [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3): an on-policy
actor-critic method that clips each policy update to keep it close to the previous policy.

## Course baseline

* The [course notebook](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/notebooks/unit1/unit1.ipynb) uses `LunarLander-v2`, trains PPO for 1,000,000 timesteps and evaluates over 10 episodes.
* Certification asks for a result (mean reward − std) of at least 200 ([course page](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/units/en/unit1/hands-on.mdx)).

## My changes vs course

Added or changed compared with the [course notebook](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/notebooks/unit1/unit1.ipynb):

* Uses `LunarLander-v3`.
* `lunarlander.ipynb` evaluates over 25 episodes.
* Adds video recording, in-notebook playback and, in `lunarlander.ipynb`, a `replay.mp4` upload.

The PPO settings match the course solution. Details: [`results/course_diff.md`](results/course_diff.md).

## Results

| model | environment | mean reward ± std | evaluation episodes | source |
|---|---|---|---|---|
| [elliemci/ppo-LunarLander-v2](https://huggingface.co/elliemci/ppo-LunarLander-v2) | LunarLander-v3 | 273.36 ± 16.71 | 10, deterministic | [results.json](https://huggingface.co/elliemci/ppo-LunarLander-v2/blob/main/results.json) |
| [elliemci/ppo-LunarLander-v3](https://huggingface.co/elliemci/ppo-LunarLander-v3) | LunarLander-v3 | 250.71 ± 18.42 | 10, deterministic | [results.json](https://huggingface.co/elliemci/ppo-LunarLander-v3/blob/main/results.json) |

Both repositories hold a model trained on `LunarLander-v3`; the `v2` in the first name is the repository name only.

Both saved models record the same settings: 1,015,808 timesteps, 16 environments, `n_steps` 1024, `batch_size` 64,
`n_epochs` 4, `gamma` 0.999, `gae_lambda` 0.98, `ent_coef` 0.01, learning rate 0.0003. Source: the `data` file in each saved model
([v2](https://huggingface.co/elliemci/ppo-LunarLander-v2/blob/main/ppo-LunarLander-v2/data), [v3](https://huggingface.co/elliemci/ppo-LunarLander-v3/blob/main/ppo-LunarLander-v3/data)).

Results (mean − std): 256.65 for v2 and 232.29 for v3.

My PPO from scratch on the same environment is in [Unit 8.1](../unit8a-ppo-from-scratch).

## Preview

| ppo-LunarLander-v2 | ppo-LunarLander-v3 |
|---|---|
| ![ppo-LunarLander-v2 agent](../../assets/gifs/ppo-LunarLander-v2.gif) | ![ppo-LunarLander-v3 agent](../../assets/gifs/ppo-LunarLander-v3.gif) |

## Hugging Face models

[elliemci/ppo-LunarLander-v2](https://huggingface.co/elliemci/ppo-LunarLander-v2) · [elliemci/ppo-LunarLander-v3](https://huggingface.co/elliemci/ppo-LunarLander-v3)

## How to run

| notebook | trains | open |
|---|---|---|
| [`lunarlander.ipynb`](lunarlander.ipynb) | `ppo-LunarLander-v2` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit1-ppo-lunarlander/lunarlander.ipynb) |
| [`lunarlander_ppoipynb.ipynb`](lunarlander_ppoipynb.ipynb) | `ppo-LunarLander-v3` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit1-ppo-lunarlander/lunarlander_ppoipynb.ipynb) |

Change the Google Drive `%cd` folder to your own, and change `repo_id` before running the cells that publish to the Hub.
