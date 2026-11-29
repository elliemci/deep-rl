# Unit 4: REINFORCE on CartPole and PixelCopter

Course material: the notebook is adapted from the [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit4/introduction).

## Goal

Balance a pole on a cart (`CartPole-v1`) and fly a helicopter through obstacles (`Pixelcopter-PLE-v0`).

## Algorithm

REINFORCE (Monte Carlo policy gradient): play a whole episode with the current policy network, then raise the probability of
each action in proportion to the discounted return that followed it.

## Course baseline

* Certification asks for a result (mean reward − std) of at least 350 on CartPole and 5 on PixelCopter ([course page](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/units/en/unit4/hands-on.mdx)).
* Course settings ([course notebook](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/notebooks/unit4/unit4.ipynb)): CartPole `h_size` 16, 1,000 episodes, `max_t` 1000, `gamma` 1.0, `lr` 0.01, 10 evaluation episodes;
  PixelCopter 50,000 episodes.

## My changes vs course

Added or changed compared with the [course notebook](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/notebooks/unit4/unit4.ipynb):

* CartPole: `h_size` 64, 1,500 episodes, `max_t` 500, `gamma` 0.99, `lr` 0.001, 50 evaluation episodes
  ([hyperparameters.json](https://huggingface.co/elliemci/Reinforce-CartPole/blob/main/hyperparameters.json)).
* PixelCopter: 10,000 episodes ([hyperparameters.json](https://huggingface.co/elliemci/Reinforce-PixelCopter/blob/main/hyperparameters.json)).
* Uses Gymnasium's `reset`/`step` signatures, and adds a Gymnasium wrapper for PixelCopter.
* Adds a second REINFORCE experiment built with `torch.nn.Sequential`, checkpoint saving and reloading, and its own video recording with rotation.
* Fixes the hyperparameter JSON dump ([`41077e2`](https://github.com/elliemci/deep-rl/commit/41077e2),
  [`9870b2b`](https://github.com/elliemci/deep-rl/commit/9870b2b)).

Details: [`results/course_diff.md`](results/course_diff.md).

## Results

| model | mean reward ± std | evaluation episodes | result (mean − std) | source |
|---|---|---|---|---|
| [elliemci/Reinforce-CartPole](https://huggingface.co/elliemci/Reinforce-CartPole) | 500.00 ± 0.00 | 50 | 500.00 | [results.json](https://huggingface.co/elliemci/Reinforce-CartPole/blob/main/results.json), ± from [model card](https://huggingface.co/elliemci/Reinforce-CartPole/blob/main/README.md) |
| [elliemci/Reinforce-PixelCopter](https://huggingface.co/elliemci/Reinforce-PixelCopter) | 46.50 ± 41.02 | 10 | 5.48 | [results.json](https://huggingface.co/elliemci/Reinforce-PixelCopter/blob/main/results.json), ± from [model card](https://huggingface.co/elliemci/Reinforce-PixelCopter/blob/main/README.md) |

## Preview

| CartPole-v1 | Pixelcopter-PLE-v0 |
|---|---|
| ![CartPole agent](../../assets/gifs/Reinforce-CartPole.gif) | ![PixelCopter agent](../../assets/gifs/Reinforce-PixelCopter.gif) |

## Hugging Face models

[elliemci/Reinforce-CartPole](https://huggingface.co/elliemci/Reinforce-CartPole) · [elliemci/Reinforce-PixelCopter](https://huggingface.co/elliemci/Reinforce-PixelCopter)

## How to run

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit4-reinforce/reinforce_agent.ipynb)

* Change the Google Drive `%cd` folder to your own.
* The `push_to_hub` calls publish to the Hub: change `repo_id` first.
* PixelCopter needs the PyGame Learning Environment, installed by the notebook. The cell that loads `pixelcopter_checkpoint.pth` needs your own
  checkpoint.
