# Unit 3: DQN on Atari Space Invaders

Course material: the notebook is adapted from the [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit3/introduction).

## Goal

Score as many points as possible in `SpaceInvadersNoFrameskip-v4`, learning from screen frames.

## Algorithm

Deep Q-Network (DQN) with a convolutional policy on 4 stacked frames, a replay buffer and a target network, trained with
[RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo).

## Course baseline

* Certification asks for a result of at least 200, where result = mean reward − std ([course page](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/units/en/unit3/hands-on.mdx)).
* The [course notebook](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/notebooks/unit3/unit3.ipynb) configures 1,000,000 timesteps; the [course page](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/units/en/unit3/hands-on.mdx) configures 10,000,000.

## My changes vs course

Compared with the [course notebook](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/notebooks/unit3/unit3.ipynb):

* Runs the RL Zoo train, evaluate and push commands with arguments filled in, including a run that continues from a saved `best_model.zip`.
* Adds cells for Gymnasium/ALE environment checks, video recording and upload, and short Stable-Baselines3 experiments.
* Keeps three config files in [`configs/`](configs): a short 50,000-step `dqn.yml`, a 10,000,000-step `dqn_0.yml` and a tuned `best_params.yml`.
* Beyond the notebook: an Optuna study (the course covers Optuna in [a bonus unit](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/units/en/unitbonus2/optuna.mdx)).

The published agent's [`config.yml`](https://huggingface.co/elliemci/dqn-SpaceInvadersNoFrameskip-v4/blob/main/config.yml) records 10,000,000 timesteps, batch size 32 and learning rate 0.0001. The published weights are the best model of that run, saved at 3,750,000 steps (the `data` file in the [model zip](https://huggingface.co/elliemci/dqn-SpaceInvadersNoFrameskip-v4/blob/main/dqn-SpaceInvadersNoFrameskip-v4.zip)). Details: [`results/course_diff.md`](results/course_diff.md).

## Results

| model | mean reward ± std | evaluation episodes | result (mean − std) | source |
|---|---|---|---|---|
| [elliemci/dqn-SpaceInvadersNoFrameskip-v4](https://huggingface.co/elliemci/dqn-SpaceInvadersNoFrameskip-v4) | 986.50 ± 474.08 | 10, non-deterministic | 512.42 | [results.json](https://huggingface.co/elliemci/dqn-SpaceInvadersNoFrameskip-v4/blob/main/results.json) |

Optuna study with RL Zoo: 7 trials, 6 completed, best value 253.0 ([`results/optuna_summary.json`](results/optuna_summary.json)). The published
agent uses the default parameters, not the tuned ones. Training steps per trial are not recorded, so 253.0 is not comparable with the score above.

The BeamRider agent that the notebook downloads is a pretrained model from the `sb3` organisation, **not my work**.

## Preview

![DQN agent playing Space Invaders](../../assets/gifs/dqn-SpaceInvadersNoFrameskip-v4.gif)

## Hugging Face models

[elliemci/dqn-SpaceInvadersNoFrameskip-v4](https://huggingface.co/elliemci/dqn-SpaceInvadersNoFrameskip-v4)

## How to run

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit3-dqn-atari/atari_invaderts.ipynb)

* Needs a GPU runtime. Change the Google Drive `%cd` folder to your own.
* The notebook reads `dqn.yml` from its working folder: copy a file from [`configs/`](configs) there. Use `dqn_0.yml` for 10,000,000 steps.
* The `rl_zoo3.push_to_hub` and `upload_file` cells publish to the Hub: change the organisation and repository names first.
* The `render_mode='human'` cell needs a display.
