# Unit 8.2: Asynchronous PPO on VizDoom

Course material: the notebook is adapted from the [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit8/introduction).

## Goal

Stay alive by collecting health packs (`doom_health_gathering_supreme`), and fight down a corridor to reach a goal (`doom_deadly_corridor`).

## Algorithm

Asynchronous PPO (APPO) with [Sample Factory](https://www.samplefactory.dev): rollout workers and the learner run in parallel,
which gives high throughput on pixel observations.

## Course baseline

* Certification asks for a `doom_health_gathering_supreme` result (mean reward − std) of at least 5 ([course page](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/units/en/unit8/hands-on-sf.mdx)).
* The course trains for 4,000,000 environment steps and suggests trying other scenarios such as `doom_deadly_corridor`
  ([course page](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/units/en/unit8/hands-on-sf.mdx)).

## My changes vs course

Added or changed compared with the [course notebook](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/notebooks/unit8/unit8_part2.ipynb):

* Trains for 5,000,000 environment steps, with resume-from-checkpoint flags and Weights & Biases logging.
* Trains, evaluates and publishes the course-suggested `doom_deadly_corridor` scenario.
* Patches checkpoint loading to use `weights_only=False`.
* Reads the Hugging Face and W&B keys from Colab secrets.

Saved run settings: [`train_dir/`](train_dir). Details: [`results/course_diff.md`](results/course_diff.md).

## Results

| model | mean reward ± std | evaluation episodes | result (mean − std) | source |
|---|---|---|---|---|
| [elliemci/doom_health_gathering_supreme](https://huggingface.co/elliemci/doom_health_gathering_supreme) | 13.81 ± 4.52 | not recorded | 9.29 | [model card](https://huggingface.co/elliemci/doom_health_gathering_supreme/blob/main/README.md) |
| [elliemci/deadly_corridor_experiment](https://huggingface.co/elliemci/deadly_corridor_experiment) | 8.92 ± 7.43 | 10 | 1.49 | [model card](https://huggingface.co/elliemci/deadly_corridor_experiment/blob/main/README.md); episodes: [notebook output](vizDoom.ipynb) |

The two scenarios have different reward scales.

## Preview

| doom_health_gathering_supreme | doom_deadly_corridor |
|---|---|
| ![Health gathering agent](../../assets/gifs/doom_health_gathering_supreme.gif) | ![Deadly corridor agent](../../assets/gifs/deadly_corridor_experiment.gif) |

## Hugging Face models

[elliemci/doom_health_gathering_supreme](https://huggingface.co/elliemci/doom_health_gathering_supreme) · [elliemci/deadly_corridor_experiment](https://huggingface.co/elliemci/deadly_corridor_experiment)

## How to run

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit8b-sample-factory-vizdoom/vizDoom.ipynb)

* Needs Linux (VizDoom system packages) and a GPU runtime. Change the Google Drive `%cd` folder to your own.
* Add `HF_TOKEN` and `WANDB_API_KEY` as Colab secrets, never in a cell.
* The cells with `--push_to_hub` publish to the Hub: change the username and repository names first.
