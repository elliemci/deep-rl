# Bonus Unit 1: Huggy (Unity ML-Agents)

Course material: the notebook comes from the [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unitbonus1/introduction).

![Huggy: course illustration, not my agent](https://huggingface.co/datasets/huggingface-deep-rl-course/course-images/resolve/main/en/notebooks/unit-bonus1/huggy-cover.jpeg)

*Course illustration, not my agent (image from the Hugging Face Deep RL Course).*

## Goal

Train Huggy the dog to fetch a stick.

## Algorithm

PPO (Proximal Policy Optimization) with the [Unity ML-Agents](https://github.com/Unity-Technologies/ml-agents) trainer: an
on-policy actor-critic method that clips each policy update to keep it close to the previous policy.

## Results

| model | steps | mean reward at final checkpoint | range over 11 checkpoints |
|---|---|---|---|
| [elliemci/ppo-Huggy](https://huggingface.co/elliemci/ppo-Huggy) | 2,000,007 | 3.79 | 3.55 to 4.14 |

Source: [`run_logs/training_status.json`](https://huggingface.co/elliemci/ppo-Huggy/blob/main/run_logs/training_status.json) in the model repo.
These are training-time mean rewards from the stochastic policy. A separate evaluation is not recorded.
Hyperparameters are in the model repo's [`configuration.yaml`](https://huggingface.co/elliemci/ppo-Huggy/blob/main/configuration.yaml).

## How to run

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/train-hf-environment/training_Huggy.ipynb)

[`training_Huggy.ipynb`](training_Huggy.ipynb) installs ML-Agents, downloads the Huggy executable, writes the PPO config, trains and
pushes to the Hub. It was written for Colab with Google Drive mounted: change the first cell's folder to your own.
It needs a Linux Unity executable, so it does not run in this repo's local tests.

Download the trained model:

```bash
mlagents-load-from-hf --repo-id="elliemci/ppo-Huggy" --local-dir="./downloads"
```

The Huggy web viewer currently hangs, so there is no "watch in browser" link.
