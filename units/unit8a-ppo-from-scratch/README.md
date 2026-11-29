# Unit 8.1: PPO from scratch

Course material: this is the course's [Unit 8 exercise](https://huggingface.co/learn/deep-rl-course/unit8/introduction), a PPO
implementation following the [CleanRL](https://docs.cleanrl.dev/rl-algorithms/ppo/) `ppo.py` design. What I added is a longer
training run and a larger evaluation.

## Goal

Implement PPO in PyTorch and train it on Gymnasium's `LunarLander-v3`.

## Algorithm

PPO with generalized advantage estimation, a clipped policy loss and a clipped value loss. The actor and critic are separate
networks, each with two hidden layers of 64 units.

## Preview

![ppo-LunarLander-v1 agent, trained with my PPO implementation](../../assets/gifs/ppo-LunarLander-v1.gif)

## Results

| model | evaluation | episodes | mean reward ± std | source |
|---|---|---|---|---|
| [elliemci/ppo-LunarLander-v1](https://huggingface.co/elliemci/ppo-LunarLander-v1), 4,000,000 steps | greedy actions | 100 | 239.42 ± 31.53 | [results.json](https://huggingface.co/elliemci/ppo-LunarLander-v1/blob/main/results.json) |
| the same model | sampled actions | 10 | 158.03 ± 22.29 | [model card](model_card_ppo-LunarLander-v1.md) |
| [elliemci/ppo-LunarLander-v2-cleanRL](https://huggingface.co/elliemci/ppo-LunarLander-v2-cleanRL), earlier run, 1,000,000 steps ([card](https://huggingface.co/elliemci/ppo-LunarLander-v2-cleanRL)) | not recorded | 10 | 4.57 ± 117.24 | [results.json](https://huggingface.co/elliemci/ppo-LunarLander-v2-cleanRL/blob/main/results.json) |

The two models were evaluated with different protocols. The 4M-step result is one training run with one seed.
Training settings are in the [model card](model_card_ppo-LunarLander-v1.md).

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
