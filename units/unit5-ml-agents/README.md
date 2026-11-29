# Unit 5: Unity ML-Agents (SnowballTarget and Pyramids)

Course material: the notebooks come from the [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit5/introduction).

## Goal

* **SnowballTarget:** train an agent to hit targets with snowballs.
* **Pyramids:** press a button, knock over the pyramid that appears and reach the gold brick.

## Algorithm

PPO with the [Unity ML-Agents](https://github.com/Unity-Technologies/ml-agents) trainer. Pyramids adds
[Random Network Distillation](https://arxiv.org/abs/1810.12894) (RND), a curiosity bonus that rewards visiting unfamiliar states
and helps when the environment's own reward is rare.

## Course baseline

* Certification only asks you to push the trained models ([course page](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/units/en/unit5/hands-on.mdx)).
* The [course page](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/units/en/unit5/hands-on.mdx) gives a preliminary SnowballTarget config with `max_steps` 200000 to be modified, and asks to set Pyramids
  `max_steps` to 1,000,000.

## My changes vs course

Compared with the [course notebook](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/notebooks/unit5/unit5.ipynb):

* Changes the Colab Python 3.10 setup: different install commands and pinned package versions.
* Records an evaluation run and turns it into a video, and adds file and version checks.
* The published configs record longer training: `max_steps` 5,000,000 for SnowballTarget
  ([configuration.yaml](https://huggingface.co/elliemci/ppo-Snowball-Target/blob/main/configuration.yaml)) and 3,000,000 for Pyramids
  ([configuration.yaml](https://huggingface.co/elliemci/ppo-Pyramids/blob/main/configuration.yaml)).

Details: [`results/course_diff.md`](results/course_diff.md).

## Results

| model | steps | mean reward at final checkpoint | other recorded value |
|---|---|---|---|
| [elliemci/ppo-Snowball-Target](https://huggingface.co/elliemci/ppo-Snowball-Target) | 4,059,440 (stopped at 4.06M of `max_steps` 5M) | not recorded (`null`) | 28.82 at 3,999,976 steps |
| [elliemci/ppo-Pyramids](https://huggingface.co/elliemci/ppo-Pyramids) | 3,000,006 (`max_steps` 3M) | 1.90 | |

Source: `run_logs/training_status.json`
([SnowballTarget](https://huggingface.co/elliemci/ppo-Snowball-Target/blob/main/run_logs/training_status.json),
[Pyramids](https://huggingface.co/elliemci/ppo-Pyramids/blob/main/run_logs/training_status.json)) and `configuration.yaml` in each model repo.
These are training-time mean rewards from the stochastic policy. A separate evaluation is not recorded.
The two environments have different reward scales, so their numbers are not comparable.

## Preview

![SnowballTarget: course illustration, not my agent](https://huggingface.co/datasets/huggingface-deep-rl-course/course-images/resolve/main/en/unit7/snowballtarget.gif)

*SnowballTarget: course illustration, not my agent (image from the Hugging Face Deep RL Course).*

![Pyramids: environment preview, not my agent](https://raw.githubusercontent.com/Unity-Technologies/ml-agents/release_22/docs/images/pyramids.png)

*Pyramids: environment preview, not my agent. Image: [Unity ML-Agents](https://github.com/Unity-Technologies/ml-agents/blob/release_22/docs/Learning-Environment-Examples.md#pyramids)
([Apache-2.0](https://github.com/Unity-Technologies/ml-agents/blob/release_22/LICENSE.md)).*

## Hugging Face models

[elliemci/ppo-Snowball-Target](https://huggingface.co/elliemci/ppo-Snowball-Target) · [elliemci/ppo-Pyramids](https://huggingface.co/elliemci/ppo-Pyramids)

## How to run

| notebook | contents | open |
|---|---|---|
| [`snowball_target.ipynb`](snowball_target.ipynb) | SnowballTarget: training, resuming, push to Hub | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit5-ml-agents/snowball_target.ipynb) |
| [`snowball_pyramid.ipynb`](snowball_pyramid.ipynb) | SnowballTarget and Pyramids: setup, training, push to Hub | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit5-ml-agents/snowball_pyramid.ipynb) |

Both were written for Colab with Google Drive mounted: change the `%cd` folder to your own. They need Linux Unity executables,
so they do not run in this repo's local tests.

Download a trained model:

```bash
mlagents-load-from-hf --repo-id="elliemci/ppo-Snowball-Target" --local-dir="./downloads"
mlagents-load-from-hf --repo-id="elliemci/ppo-Pyramids" --local-dir="./downloads"
```

The SnowballTarget and Pyramids web viewers currently hang, so there are no "watch in browser" links.
