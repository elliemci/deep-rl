# Unit 6: A2C and TQC+HER for robotic arms

Course material: the A2C notebook is adapted from the [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit6/introduction). The TQC+HER notebook is my own follow-up.

## Goal

Move a Franka Panda arm to a target (`PandaReachDense-v3`) and pick up a cube and place it at a goal (`PandaPickAndPlace-v3`).

## Algorithm

**A2C:** a synchronous advantage actor-critic on parallel environments with normalised observations and rewards.
**TQC + HER:** an off-policy critic that truncates its highest quantiles, with Hindsight Experience Replay relabelling failed episodes with
the goals they did reach.

## Course baseline

* Certification asks for a `PandaReachDense-v3` result (mean reward − std) of at least −3.5 ([course page](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/units/en/unit6/hands-on.mdx)).
* The course trains A2C for 1,000,000 timesteps, offers `PandaPickAndPlace-v3` with A2C as an optional extra, and points to TQC or SAC for
  harder robot tasks ([course notebook](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/notebooks/unit6/unit6.ipynb)).

## My changes vs course

`a2c_robot_training.ipynb`, added or changed compared with the [course notebook](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/notebooks/unit6/unit6.ipynb):

* Trains in two 500,000-step runs, reloading the model and `VecNormalize` statistics in between, for both tasks.
* Adds its own video recording, uploads of `replay.mp4`, and inspection prints.

`tqc_her_pick_and_place.ipynb` is new work with no official notebook: TQC + HER through RL Zoo, with a resumable
[launcher](tqc_launch.py), a [config](configs/tqc_panda_v3.yml) and saved [evaluation results](results).

Details: [`results/course_diff.md`](results/course_diff.md).

## Results

| model | task | mean reward ± std | success | evaluation episodes | source |
|---|---|---|---|---|---|
| [elliemci/a2c-PandaReachDense-v3](https://huggingface.co/elliemci/a2c-PandaReachDense-v3) | PandaReachDense-v3 | -0.22 ± 0.14 (result -0.36) | not recorded | 10 | [results.json](https://huggingface.co/elliemci/a2c-PandaReachDense-v3/blob/main/results.json) |
| [elliemci/a2c-PandaPickAndPlace-v3](https://huggingface.co/elliemci/a2c-PandaPickAndPlace-v3) | PandaPickAndPlace-v3 | -48.50 ± 8.53 | 3% | 100 | [100-episode file](results/eval_results_100ep.json) |
| [elliemci/tqc-PandaPickAndPlace-v3](https://huggingface.co/elliemci/tqc-PandaPickAndPlace-v3), 2M steps | PandaPickAndPlace-v3 | -30.41 ± 21.89 | 45% | 100 | [100-episode file](results/eval_results_100ep.json) |
| TQC + HER, 1M steps | PandaPickAndPlace-v3 | -34.06 ± 20.68 | 37.8% | 500 | [500-episode file](results/eval_1M_vs_2M_500ep.json) |
| [elliemci/tqc-PandaPickAndPlace-v3](https://huggingface.co/elliemci/tqc-PandaPickAndPlace-v3), 2M steps | PandaPickAndPlace-v3 | -30.86 ± 21.70 | 44.2% | 500 | [500-episode file](results/eval_1M_vs_2M_500ep.json) |

The upload check of the A2C PickAndPlace model scored -50.00 ± 0.00 over 10 episodes ([results.json](https://huggingface.co/elliemci/a2c-PandaPickAndPlace-v3/blob/main/results.json)).
**PickAndPlace is not solved**, and TQC + HER is a single training seed.

![TQC+HER evaluation success rate during training](../../assets/plots/tqc_eval_curve.png)

## Preview

| A2C, PandaReachDense-v3 | A2C, PandaPickAndPlace-v3 | TQC + HER, PandaPickAndPlace-v3 |
|---|---|---|
| ![A2C reaching agent](../../assets/gifs/a2c-PandaReachDense-v3.gif) | ![A2C pick-and-place agent](../../assets/gifs/a2c-PandaPickAndPlace-v3.gif) | ![TQC+HER pick-and-place agent](../../assets/gifs/tqc-PandaPickAndPlace-v3.gif) |

## Hugging Face models

[elliemci/a2c-PandaReachDense-v3](https://huggingface.co/elliemci/a2c-PandaReachDense-v3) · [elliemci/a2c-PandaPickAndPlace-v3](https://huggingface.co/elliemci/a2c-PandaPickAndPlace-v3) · [elliemci/tqc-PandaPickAndPlace-v3](https://huggingface.co/elliemci/tqc-PandaPickAndPlace-v3)

## How to run

| notebook | open |
|---|---|
| [`a2c_robot_training.ipynb`](a2c_robot_training.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit6-a2c-robotics/a2c_robot_training.ipynb) |
| [`tqc_her_pick_and_place.ipynb`](tqc_her_pick_and_place.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit6-a2c-robotics/tqc_her_pick_and_place.ipynb) |

* A2C notebook: change the Google Drive `%cd` folder to your own; its `package_to_hub` and `upload_file` cells publish to the Hub, so change
  the repository names first.
* TQC notebook: needs a GPU runtime. It clones this repository from `main`; set your own folder and repository name before saving or publishing.
