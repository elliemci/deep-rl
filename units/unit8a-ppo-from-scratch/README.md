# Unit 8.1: PPO from scratch

Course material: this is the course's [Unit 8 exercise](https://huggingface.co/learn/deep-rl-course/unit8/introduction), a PPO
implementation following the [CleanRL](https://docs.cleanrl.dev/rl-algorithms/ppo/) `ppo.py` design.

## Goal

Implement PPO in PyTorch and train it on Gymnasium's `LunarLander-v3`.

## Algorithm

PPO with generalized advantage estimation, a clipped policy loss and a clipped value loss. The actor and critic are separate
networks, each with two hidden layers of 64 units.

## Course baseline

* The [course notebook](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/notebooks/unit8/unit8_part1.ipynb) uses `gym==0.22` and `LunarLander-v2`, shows a 50,000-step training command and evaluates over
  10 episodes with sampled actions.
* Certification asks for a pushed model, with no minimum result ([course page](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/units/en/unit8/hands-on-cleanrl.mdx)).

## My changes vs course

Added or changed compared with the [course notebook](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/notebooks/unit8/unit8_part1.ipynb):

* Ports the code to Gymnasium and `LunarLander-v3`.
* Adds greedy-action evaluation (`--greedy-eval`) over a configurable number of episodes (`--eval-episodes`, default 100).
* Adds `--load-model` to start from, or only evaluate, a saved model.
* Trains longer: 4,000,000 steps for the published weights ([model card](model_card_ppo-LunarLander-v1.md)).
* Adds checks of sampled against greedy evaluation, a hand-written model card, and video upload cells.
* Moves GAE and the clipped policy loss into `compute_gae` and `clipped_pg_loss`, with
  [unit tests](../../tests/test_ppo.py); the maths is unchanged.

Details: [`results/course_diff.md`](results/course_diff.md).

## Results

| model | evaluation | episodes | mean reward ± std | source |
|---|---|---|---|---|
| [elliemci/ppo-LunarLander-v1](https://huggingface.co/elliemci/ppo-LunarLander-v1), 4,000,000 steps | greedy actions | 100 | 239.42 ± 31.53 | [results.json](https://huggingface.co/elliemci/ppo-LunarLander-v1/blob/main/results.json) |
| the same model | sampled actions | 10 | 158.03 ± 22.29 | [model card](model_card_ppo-LunarLander-v1.md) |
| [elliemci/ppo-LunarLander-v2-cleanRL](https://huggingface.co/elliemci/ppo-LunarLander-v2-cleanRL), earlier run, 1,000,000 steps ([card](https://huggingface.co/elliemci/ppo-LunarLander-v2-cleanRL)) | not recorded | 10 | 4.57 ± 117.24 | [results.json](https://huggingface.co/elliemci/ppo-LunarLander-v2-cleanRL/blob/main/results.json) |

The two models were evaluated with different protocols. The 4M-step result is one training run with one seed.
Training settings are in the [model card](model_card_ppo-LunarLander-v1.md).

## Preview

| 4,000,000-step run ([ppo-LunarLander-v1](https://huggingface.co/elliemci/ppo-LunarLander-v1)) | earlier 1,000,000-step run ([ppo-LunarLander-v2-cleanRL](https://huggingface.co/elliemci/ppo-LunarLander-v2-cleanRL)) |
|---|---|
| ![ppo-LunarLander-v1 agent, trained with my PPO implementation](../../assets/gifs/ppo-LunarLander-v1.gif) | ![Early PPO agent from the 1,000,000-step run](../../assets/gifs/ppo-LunarLander-v2-cleanRL.gif) |

The earlier run did not learn to land reliably (4.57 ± 117.24 over 10 episodes, see Results).

## Hugging Face models

[elliemci/ppo-LunarLander-v1](https://huggingface.co/elliemci/ppo-LunarLander-v1) · [elliemci/ppo-LunarLander-v2-cleanRL](https://huggingface.co/elliemci/ppo-LunarLander-v2-cleanRL)

## How to run

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit8a-ppo-from-scratch/ppo_implementation.ipynb)

[`ppo_implementation.ipynb`](ppo_implementation.ipynb) writes and runs [`ppo.py`](ppo.py). The model card gives this command for the
published weights:

```bash
python ppo.py --env-id="LunarLander-v3" --total-timesteps=4000000 --num-envs=8 --num-steps=1024 \
  --num-minibatches=32 --update-epochs=4 --gamma=0.999 --gae-lambda=0.98 --ent-coef=0.01
```

`ppo.py` publishes to the Hugging Face Hub when it finishes: pass your own `--repo-id`. Change the notebook's Google Drive `%cd`
folder to your own.
