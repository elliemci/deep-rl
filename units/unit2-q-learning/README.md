# Unit 2: Q-learning on FrozenLake and Taxi

Course material: the notebook is adapted from the [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit2/introduction).

## Goal

Learn to cross a frozen lake without falling in, and to pick up and drop off a taxi passenger.

## Algorithm

Tabular Q-learning: a table holds the value of each action in each state, updated after every step toward the reward plus the
discounted best value of the next state. Actions are epsilon-greedy during training and greedy during evaluation.

## Course baseline

* FrozenLake trains for 10,000 episodes and Taxi for 25,000 ([course notebook](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/notebooks/unit2/unit2.ipynb)).
* Certification asks for a Taxi result of at least 4.5, where result = mean reward − std ([course page](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/units/en/unit2/hands-on.mdx)).

## My changes vs course

Added or changed compared with the [course notebook](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/notebooks/unit2/unit2.ipynb):

* Taxi `decay_rate` is 0.0005 (course: 0.005).
* Taxi is created with `is_rainy=False, fickle_passenger=False`.
* The `record_video` loop condition is `while not (terminated or truncated)` ([`3175bb9`](https://github.com/elliemci/deep-rl/commit/3175bb9)).
* Added cells that show the recorded videos in the notebook and upload them to the Hub as `replay.mp4`.
* Added inspection prints and Colab setup (Google Drive folder, virtual display).

The other training hyperparameters match the course. Details: [`results/course_diff.md`](results/course_diff.md).

## Results

| model | mean reward ± std | evaluation episodes | result (mean − std) | source |
|---|---|---|---|---|
| [elliemci/q-FrozenLake-v1-4x4-noSlippery](https://huggingface.co/elliemci/q-FrozenLake-v1-4x4-noSlippery) | 1.00 ± 0.00 | 100 | 1.00 | [results.json](https://huggingface.co/elliemci/q-FrozenLake-v1-4x4-noSlippery/blob/main/results.json), ± from [model card](https://huggingface.co/elliemci/q-FrozenLake-v1-4x4-noSlippery/blob/main/README.md) |
| [elliemci/q-Taxi-v3-noRainy](https://huggingface.co/elliemci/q-Taxi-v3-noRainy) | 7.56 ± 2.71 | 100 | 4.85 | [results.json](https://huggingface.co/elliemci/q-Taxi-v3-noRainy/blob/main/results.json), ± from [model card](https://huggingface.co/elliemci/q-Taxi-v3-noRainy/blob/main/README.md) |

## Preview

| FrozenLake-v1 (4x4, not slippery) | Taxi-v3 (not rainy) |
|---|---|
| ![FrozenLake agent](../../assets/gifs/q-FrozenLake-v1-4x4-noSlippery.gif) | ![Taxi agent](../../assets/gifs/q-Taxi-v3-noRainy.gif) |

## Hugging Face models

[elliemci/q-FrozenLake-v1-4x4-noSlippery](https://huggingface.co/elliemci/q-FrozenLake-v1-4x4-noSlippery) · [elliemci/q-Taxi-v3-noRainy](https://huggingface.co/elliemci/q-Taxi-v3-noRainy)

## How to run

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit2-q-learning/q_learning.ipynb)

* Change the Google Drive `%cd` folder to your own.
* The `push_to_hub` and `upload_file` cells publish to the Hub: change the repository names first.
* Runs on a CPU. The virtual-display cells need Linux, as in Colab.
