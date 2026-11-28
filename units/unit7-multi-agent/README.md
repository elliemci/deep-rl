# Unit 7: Multi-agent RL (SoccerTwos)

Course material: the notebook comes from the [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit7/introduction).

![The trained SoccerTwos agent playing both teams](../../assets/gifs/poca-SoccerTwos.gif)

*My trained agent playing both teams: a screen recording of the Hugging Face browser viewer.*

## Goal

Train a team of two agents to score in the opposing goal and defend their own, in a 2-vs-2 soccer game.

## Algorithm

POCA ([MA-POCA](https://arxiv.org/abs/2111.05992)) with self-play, using the
[Unity ML-Agents](https://github.com/Unity-Technologies/ml-agents) trainer: a shared critic sees the whole team during training to judge
each agent's contribution, while the opponents are earlier snapshots of the same policy.

## Results

| model | steps | self-play ELO (start 1200) |
|---|---|---|
| [elliemci/poca-SoccerTwos](https://huggingface.co/elliemci/poca-SoccerTwos) | 11,000,010 | 1531.96 |

Source: [`run_logs/training_status.json`](https://huggingface.co/elliemci/poca-SoccerTwos/blob/main/run_logs/training_status.json) and
[`configuration.yaml`](https://huggingface.co/elliemci/poca-SoccerTwos/blob/main/configuration.yaml) in the model repo.
ELO is measured against earlier snapshots of the same agent, so it is not a measure of strength against an outside opponent.
Evaluation against a fixed baseline is not recorded.

## How to run

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit7-multi-agent/ai_vs_ai.ipynb)

[`ai_vs_ai.ipynb`](ai_vs_ai.ipynb) installs ML-Agents, trains (and resumes) POCA and pushes to the Hub. It was written for Colab with
Google Drive mounted: change the `%cd` folder to your own. It unzips `SoccerTwos.zip` from
`training-envs-executables/linux/` but does not download it; get the executable as described in the course unit first.
It does not run in this repo's local tests.

Watch the agent play: open the [SoccerTwos viewer](https://huggingface.co/spaces/unity/ML-Agents-SoccerTwos), enter `elliemci`,
choose `elliemci/poca-SoccerTwos` and `SoccerTwos.onnx`.

Download the trained model:

```bash
mlagents-load-from-hf --repo-id="elliemci/poca-SoccerTwos" --local-dir="./downloads"
```
