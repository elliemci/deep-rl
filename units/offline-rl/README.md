# Offline RL: Decision Transformer

Course material: the course's [Decision Transformer bonus section](https://huggingface.co/learn/deep-rl-course/unitbonus3/decision-transformers)
points to a Hugging Face blog tutorial. **I did not train the model used here.**

## Goal

Run a pretrained Decision Transformer in MuJoCo's `Hopper-v5` and watch an episode.

## Algorithm

Decision Transformer treats control as sequence modelling: given past states, actions and the return still wanted, a
transformer predicts the next action. It learns from a fixed dataset; here it is only used for inference.

## Course baseline

The [course page](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/units/en/unitbonus3/decision-transformers.mdx) sends you to a tutorial whose [notebook](https://github.com/huggingface/blog/blob/353e6e6b40008018ab13378a3ff691ddad6c276c/notebooks/101_train-decision-transformers.ipynb) trains a
Decision Transformer on a HalfCheetah expert dataset and evaluates it with a target return of 12000.

## My changes vs course

Compared with the [blog notebook](https://github.com/huggingface/blog/blob/353e6e6b40008018ab13378a3ff691ddad6c276c/notebooks/101_train-decision-transformers.ipynb):

* No training: loads the published `edbeeching/decision-transformer-gym-hopper-expert` model.
* Uses `Hopper-v5` with a target return of 3600 and Hopper state statistics, plus dimension checks.
* Records the episode with `RecordVideo` and shows it in the notebook.

Details: [`results/course_diff.md`](results/course_diff.md).

## Results

One episode of the pretrained model: reward 2253.55, length 610 steps (saved cell output in
[`decision_transformer.ipynb`](decision_transformer.ipynb)). One episode is not an evaluation.

## Preview

No GIF: this unit has no agent of mine.

## Hugging Face models

None of mine. Model used:
[edbeeching/decision-transformer-gym-hopper-expert](https://huggingface.co/edbeeching/decision-transformer-gym-hopper-expert).

## How to run

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/offline-rl/decision_transformer.ipynb)

* Needs Linux for headless MuJoCo rendering (EGL), as in Colab. Change the Google Drive `%cd` folder to your own.
* No cell publishes to the Hub.
