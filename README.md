# deep-rl

Agents I trained while working through the Hugging Face Deep RL Course, from tabular Q-learning to multi-agent self-play,
plus follow-up experiments. Each result below names the file it comes from.

[![tests](https://github.com/elliemci/deep-rl/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/elliemci/deep-rl/actions/workflows/tests.yml)
· [My models on Hugging Face](https://huggingface.co/elliemci)
· [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course)

## Agent gallery

17 agents on 15 cards: the first card also links two more LunarLander models. The animations without a badge are my own
agents. Cards badged "environment preview, not my agent" show images that are not mine.
Results are not comparable across environments, and the evaluation protocols differ (see each card).

<table>
<tr>
<td width="33%" valign="top">
<img src="assets/gifs/ppo-LunarLander-v2.gif" width="100%" alt="PPO (Stable-Baselines3) agent on LunarLander-v3"><br>
<b>LunarLander-v3</b><br>
PPO (Stable-Baselines3)<br>
mean reward 273.36 ± 16.71 (10 episodes)<br>
<sub>Source: <a href="https://huggingface.co/elliemci/ppo-LunarLander-v2/blob/main/results.json">results.json</a></sub><br>
<sub><code>ppo-LunarLander-v2</code></sub><br>
<a href="https://huggingface.co/elliemci/ppo-LunarLander-v2"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-sm.svg" alt="ppo-LunarLander-v2 on Hugging Face"></a>
<br><sub>More LunarLander-v3 models:<br>
<a href="https://huggingface.co/elliemci/ppo-LunarLander-v3">elliemci/ppo-LunarLander-v3</a> (PPO, Stable-Baselines3): 250.71 ± 18.42 (10 episodes), <a href="https://huggingface.co/elliemci/ppo-LunarLander-v3/blob/main/results.json">results.json</a><br>
<a href="https://huggingface.co/elliemci/ppo-LunarLander-v1">elliemci/ppo-LunarLander-v1</a> (PPO from scratch): 239.42 ± 31.53 (100 episodes, greedy), <a href="https://huggingface.co/elliemci/ppo-LunarLander-v1/blob/main/results.json">results.json</a></sub>
</td>
<td width="33%" valign="top">
<img src="https://huggingface.co/datasets/huggingface-deep-rl-course/course-images/resolve/main/en/notebooks/unit-bonus1/huggy-cover.jpeg" width="100%" alt="Huggy: environment preview, not my agent"><br>
<img src="https://img.shields.io/badge/environment%20preview-not%20my%20agent-orange" alt="environment preview, not my agent"><br>
<b>Huggy (Unity ML-Agents, no version id)</b><br>
PPO<br>
training mean reward 3.79 at 2,000,007 steps<br>
<sub>Source: <a href="https://huggingface.co/elliemci/ppo-Huggy/blob/main/run_logs/training_status.json">training_status.json</a></sub><br>
<sub><code>ppo-Huggy</code></sub><br>
<a href="https://huggingface.co/elliemci/ppo-Huggy"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-sm.svg" alt="ppo-Huggy on Hugging Face"></a>
</td>
<td width="33%" valign="top">
<img src="assets/gifs/q-FrozenLake-v1-4x4-noSlippery.gif" width="100%" alt="Tabular Q-learning agent on FrozenLake-v1 (4x4, not slippery)"><br>
<b>FrozenLake-v1 (4x4, not slippery)</b><br>
Tabular Q-learning<br>
mean reward 1.00 ± 0.00 (100 episodes)<br>
<sub>Source: <a href="https://huggingface.co/elliemci/q-FrozenLake-v1-4x4-noSlippery/blob/main/results.json">results.json</a>, ± from <a href="https://huggingface.co/elliemci/q-FrozenLake-v1-4x4-noSlippery/blob/main/README.md">model card</a></sub><br>
<sub><code>q-FrozenLake-v1-4x4-noSlippery</code></sub><br>
<a href="https://huggingface.co/elliemci/q-FrozenLake-v1-4x4-noSlippery"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-sm.svg" alt="q-FrozenLake-v1-4x4-noSlippery on Hugging Face"></a>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<img src="assets/gifs/q-Taxi-v3-noRainy.gif" width="100%" alt="Tabular Q-learning agent on Taxi-v3 (not rainy)"><br>
<b>Taxi-v3 (not rainy)</b><br>
Tabular Q-learning<br>
mean reward 7.56 ± 2.71 (100 episodes)<br>
<sub>Source: <a href="https://huggingface.co/elliemci/q-Taxi-v3-noRainy/blob/main/results.json">results.json</a>, ± from <a href="https://huggingface.co/elliemci/q-Taxi-v3-noRainy/blob/main/README.md">model card</a></sub><br>
<sub><code>q-Taxi-v3-noRainy</code></sub><br>
<a href="https://huggingface.co/elliemci/q-Taxi-v3-noRainy"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-sm.svg" alt="q-Taxi-v3-noRainy on Hugging Face"></a>
</td>
<td width="33%" valign="top">
<img src="assets/gifs/dqn-SpaceInvadersNoFrameskip-v4.gif" width="100%" alt="DQN (RL Zoo) agent on SpaceInvadersNoFrameskip-v4"><br>
<b>SpaceInvadersNoFrameskip-v4</b><br>
DQN (RL Zoo)<br>
mean reward 986.50 ± 474.08 (10 episodes, non-deterministic)<br>
<sub>Source: <a href="https://huggingface.co/elliemci/dqn-SpaceInvadersNoFrameskip-v4/blob/main/results.json">results.json</a></sub><br>
<sub><code>dqn-SpaceInvadersNoFrameskip-v4</code></sub><br>
<a href="https://huggingface.co/elliemci/dqn-SpaceInvadersNoFrameskip-v4"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-sm.svg" alt="dqn-SpaceInvadersNoFrameskip-v4 on Hugging Face"></a>
</td>
<td width="33%" valign="top">
<img src="assets/gifs/Reinforce-CartPole.gif" width="100%" alt="REINFORCE agent on CartPole-v1"><br>
<b>CartPole-v1</b><br>
REINFORCE<br>
mean reward 500.00 ± 0.00 (50 episodes)<br>
<sub>Source: <a href="https://huggingface.co/elliemci/Reinforce-CartPole/blob/main/results.json">results.json</a>, ± from <a href="https://huggingface.co/elliemci/Reinforce-CartPole/blob/main/README.md">model card</a></sub><br>
<sub><code>Reinforce-CartPole</code></sub><br>
<a href="https://huggingface.co/elliemci/Reinforce-CartPole"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-sm.svg" alt="Reinforce-CartPole on Hugging Face"></a>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<img src="assets/gifs/Reinforce-PixelCopter.gif" width="100%" alt="REINFORCE agent on Pixelcopter-PLE-v0"><br>
<b>Pixelcopter-PLE-v0</b><br>
REINFORCE<br>
mean reward 46.50 ± 41.02 (10 episodes)<br>
<sub>Source: <a href="https://huggingface.co/elliemci/Reinforce-PixelCopter/blob/main/results.json">results.json</a>, ± from <a href="https://huggingface.co/elliemci/Reinforce-PixelCopter/blob/main/README.md">model card</a></sub><br>
<sub><code>Reinforce-PixelCopter</code></sub><br>
<a href="https://huggingface.co/elliemci/Reinforce-PixelCopter"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-sm.svg" alt="Reinforce-PixelCopter on Hugging Face"></a>
</td>
<td width="33%" valign="top">
<img src="https://huggingface.co/datasets/huggingface-deep-rl-course/course-images/resolve/main/en/unit7/snowballtarget.gif" width="100%" alt="SnowballTarget: environment preview, not my agent"><br>
<img src="https://img.shields.io/badge/environment%20preview-not%20my%20agent-orange" alt="environment preview, not my agent"><br>
<b>SnowballTarget (Unity ML-Agents, no version id)</b><br>
PPO<br>
training mean reward 28.82 at 3,999,976 steps; final model (4,059,440 steps) not recorded<br>
<sub>Source: <a href="https://huggingface.co/elliemci/ppo-Snowball-Target/blob/main/run_logs/training_status.json">training_status.json</a></sub><br>
<sub><code>ppo-Snowball-Target</code></sub><br>
<a href="https://huggingface.co/elliemci/ppo-Snowball-Target"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-sm.svg" alt="ppo-Snowball-Target on Hugging Face"></a>
</td>
<td width="33%" valign="top">
<img src="https://raw.githubusercontent.com/Unity-Technologies/ml-agents/release_22/docs/images/pyramids.png" width="100%" alt="Pyramids: environment preview, not my agent"><br>
<img src="https://img.shields.io/badge/environment%20preview-not%20my%20agent-orange" alt="environment preview, not my agent"><br>
<sub>Image: <a href="https://github.com/Unity-Technologies/ml-agents/blob/release_22/docs/Learning-Environment-Examples.md#pyramids">Unity ML-Agents</a> (<a href="https://github.com/Unity-Technologies/ml-agents/blob/release_22/LICENSE.md">Apache-2.0</a>)</sub><br>
<b>Pyramids (Unity ML-Agents, no version id)</b><br>
PPO + RND<br>
training mean reward 1.90 at 3,000,006 steps<br>
<sub>Source: <a href="https://huggingface.co/elliemci/ppo-Pyramids/blob/main/run_logs/training_status.json">training_status.json</a></sub><br>
<sub><code>ppo-Pyramids</code></sub><br>
<a href="https://huggingface.co/elliemci/ppo-Pyramids"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-sm.svg" alt="ppo-Pyramids on Hugging Face"></a>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<img src="assets/gifs/a2c-PandaReachDense-v3.gif" width="100%" alt="A2C agent on PandaReachDense-v3"><br>
<b>PandaReachDense-v3</b><br>
A2C<br>
mean reward -0.22 ± 0.14 (10 episodes)<br>
<sub>Source: <a href="https://huggingface.co/elliemci/a2c-PandaReachDense-v3/blob/main/results.json">results.json</a></sub><br>
<sub><code>a2c-PandaReachDense-v3</code></sub><br>
<a href="https://huggingface.co/elliemci/a2c-PandaReachDense-v3"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-sm.svg" alt="a2c-PandaReachDense-v3 on Hugging Face"></a>
</td>
<td width="33%" valign="top">
<img src="assets/gifs/a2c-PandaPickAndPlace-v3.gif" width="100%" alt="A2C (did not learn the task) agent on PandaPickAndPlace-v3"><br>
<b>PandaPickAndPlace-v3</b><br>
A2C (did not learn the task)<br>
3% success, reward -48.50 ± 8.53 (100 episodes); upload check -50.00 ± 0.00 (10 episodes)<br>
<sub>Source: <a href="units/unit6-a2c-robotics/results/eval_results_100ep.json">eval_results_100ep.json</a>, <a href="https://huggingface.co/elliemci/a2c-PandaPickAndPlace-v3/blob/main/results.json">results.json</a></sub><br>
<sub><code>a2c-PandaPickAndPlace-v3</code></sub><br>
<a href="https://huggingface.co/elliemci/a2c-PandaPickAndPlace-v3"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-sm.svg" alt="a2c-PandaPickAndPlace-v3 on Hugging Face"></a>
</td>
<td width="33%" valign="top">
<img src="assets/gifs/tqc-PandaPickAndPlace-v3.gif" width="100%" alt="TQC + HER (beyond the course) agent on PandaPickAndPlace-v3"><br>
<b>PandaPickAndPlace-v3</b><br>
TQC + HER (beyond the course)<br>
44.2% success, reward -30.86 ± 21.70 (500 episodes, 2M steps)<br>
<sub>Source: <a href="units/unit6-a2c-robotics/results/eval_1M_vs_2M_500ep.json">eval_1M_vs_2M_500ep.json</a></sub><br>
<sub><code>tqc-PandaPickAndPlace-v3</code></sub><br>
<a href="https://huggingface.co/elliemci/tqc-PandaPickAndPlace-v3"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-sm.svg" alt="tqc-PandaPickAndPlace-v3 on Hugging Face"></a>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<img src="assets/gifs/poca-SoccerTwos.gif" width="100%" alt="POCA with self-play agent on SoccerTwos (Unity ML-Agents, no version id)"><br>
<b>SoccerTwos (Unity ML-Agents, no version id)</b><br>
POCA with self-play<br>
self-play ELO 1531.96 (start 1200) at 11,000,010 steps<br>
<sub>Source: <a href="https://huggingface.co/elliemci/poca-SoccerTwos/blob/main/run_logs/training_status.json">training_status.json</a>, <a href="https://huggingface.co/elliemci/poca-SoccerTwos/blob/main/configuration.yaml">configuration.yaml</a></sub><br>
<sub><code>poca-SoccerTwos</code></sub><br>
<a href="https://huggingface.co/elliemci/poca-SoccerTwos"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-sm.svg" alt="poca-SoccerTwos on Hugging Face"></a>
</td>
<td width="33%" valign="top">
<img src="assets/gifs/doom_health_gathering_supreme.gif" width="100%" alt="APPO (Sample Factory) agent on VizDoom doom_health_gathering_supreme"><br>
<b>VizDoom doom_health_gathering_supreme</b><br>
APPO (Sample Factory)<br>
mean reward 13.81 ± 4.52 (episodes not recorded)<br>
<sub>Source: <a href="https://huggingface.co/elliemci/doom_health_gathering_supreme/blob/main/README.md">model card</a></sub><br>
<sub><code>doom_health_gathering_supreme</code></sub><br>
<a href="https://huggingface.co/elliemci/doom_health_gathering_supreme"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-sm.svg" alt="doom_health_gathering_supreme on Hugging Face"></a>
</td>
<td width="33%" valign="top">
<img src="assets/gifs/deadly_corridor_experiment.gif" width="100%" alt="APPO (Sample Factory, extra scenario) agent on VizDoom doom_deadly_corridor"><br>
<b>VizDoom doom_deadly_corridor</b><br>
APPO (Sample Factory, extra scenario)<br>
mean reward 8.92 ± 7.43 (10 episodes)<br>
<sub>Source: <a href="https://huggingface.co/elliemci/deadly_corridor_experiment/blob/main/README.md">model card</a>, episodes from the <a href="units/unit8b-sample-factory-vizdoom/vizDoom.ipynb">notebook output</a></sub><br>
<sub><code>deadly_corridor_experiment</code></sub><br>
<a href="https://huggingface.co/elliemci/deadly_corridor_experiment"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-sm.svg" alt="deadly_corridor_experiment on Hugging Face"></a>
</td>
</tr>
</table>

## My work beyond the course

### TQC + HER on PandaPickAndPlace-v3

The course trains A2C on PandaPickAndPlace as an optional extra and suggests TQC or SAC for harder tasks
([course notebook](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/notebooks/unit6/unit6.ipynb)).
I followed that suggestion: TQC+HER trained to 2M steps with resumable checkpoints, evaluated against the A2C agent (44.2% vs 3% success; sources:
[500-episode file](units/unit6-a2c-robotics/results/eval_1M_vs_2M_500ep.json) for TQC+HER, [100-episode file](units/unit6-a2c-robotics/results/eval_results_100ep.json) for A2C).
TQC was trained with Hindsight Experience Replay through RL Zoo. **The task is not solved**, and this is a single training seed.

| agent | steps | evaluation episodes | success | mean reward ± std | source |
|---|---|---|---|---|---|
| A2C | 500k + 500k ([notebook](units/unit6-a2c-robotics/a2c_robot_training.ipynb)) | 100 | 3% | -48.50 ± 8.53 | [100-episode file](units/unit6-a2c-robotics/results/eval_results_100ep.json) |
| TQC + HER | 2M | 100 | 45% | -30.41 ± 21.89 | [100-episode file](units/unit6-a2c-robotics/results/eval_results_100ep.json) |
| TQC + HER | 1M | 500 | 37.8% | -34.06 ± 20.68 | [500-episode file](units/unit6-a2c-robotics/results/eval_1M_vs_2M_500ep.json) |
| TQC + HER | 2M | 500 | 44.2% | -30.86 ± 21.70 | [500-episode file](units/unit6-a2c-robotics/results/eval_1M_vs_2M_500ep.json) |

![TQC+HER evaluation success rate during training](assets/plots/tqc_eval_curve.png)

Notebook, config and launcher: [`units/unit6-a2c-robotics`](units/unit6-a2c-robotics).

### PPO from scratch: longer retraining

Writing `ppo.py` is the course's Unit 8 exercise. What I added: a Gymnasium port (`LunarLander-v3`), greedy-action evaluation,
a `--load-model` option, and a longer run with a larger evaluation
([diff against the course notebook](units/unit8a-ppo-from-scratch/results/course_diff.md)). After 4M steps the
agent scores **239.42 ± 31.53** over 100 greedy episodes ([results.json](https://huggingface.co/elliemci/ppo-LunarLander-v1/blob/main/results.json));
with sampled actions it scores 158.03 ± 22.29 over 10 episodes ([model card](https://huggingface.co/elliemci/ppo-LunarLander-v1)). My earlier published run scored
4.57 ± 117.24 over 10 episodes ([results.json](https://huggingface.co/elliemci/ppo-LunarLander-v2-cleanRL/blob/main/results.json)). The two evaluations used different protocols.

### An extra VizDoom scenario

Besides Health Gathering Supreme: a course-suggested extra scenario (`doom_deadly_corridor`) that I trained and published,
using APPO ([course page](https://github.com/huggingface/deep-rl-class/blob/dbc53d83582884d06fb2a4b9e388405afdd34b18/units/en/unit8/hands-on-sf.mdx)): mean reward 8.92 ± 7.43
over 10 evaluation episodes
([model card](https://huggingface.co/elliemci/deadly_corridor_experiment); episodes from the [notebook output](units/unit8b-sample-factory-vizdoom/vizDoom.ipynb)).

### Hyperparameter search for DQN on SpaceInvaders

I ran an Optuna study with RL Zoo (7 trials, 6 completed; best value 253.0); the published agent uses the default parameters,
not the tuned ones. Summary: [`optuna_summary.json`](units/unit3-dqn-atari/results/optuna_summary.json). Training steps per trial
are not recorded, so the study value is not comparable with the published agent's score.

### Notebook fixes

* [`3175bb9`](https://github.com/elliemci/deep-rl/commit/3175bb9): Unit 2, fixed the `record_video` loop condition.
* [`41077e2`](https://github.com/elliemci/deep-rl/commit/41077e2): Unit 4, fixed a `json.dump` typo.
* [`9870b2b`](https://github.com/elliemci/deep-rl/commit/9870b2b): Unit 4, made the hyperparameter JSON dump handle NumPy integers.

## Course material

* The notebooks and exercises come from the [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course)
  ([huggingface/deep-rl-class](https://github.com/huggingface/deep-rl-class)); the copies here include my runs and edits.
* **Not my work:** the DQN BeamRider agent that the Unit 3 notebook downloads is a pretrained model from the `sb3` organisation.
* **Not my work:** the offline RL notebook runs a pretrained Decision Transformer
  (`edbeeching/decision-transformer-gym-hopper-expert`); I did not train it.
* **Not my work:** the Huggy and SnowballTarget pictures are course images, and the Pyramids picture comes from the
  [Unity ML-Agents documentation](https://github.com/Unity-Technologies/ml-agents/blob/release_22/docs/Learning-Environment-Examples.md#pyramids). All three are environment previews.

## Algorithms covered

| algorithm | where |
|---|---|
| Tabular Q-learning | [Unit 2](units/unit2-q-learning) |
| DQN | [Unit 3](units/unit3-dqn-atari) |
| REINFORCE | [Unit 4](units/unit4-reinforce) |
| A2C | [Unit 6](units/unit6-a2c-robotics) |
| PPO | [Unit 1](units/unit1-ppo-lunarlander), [Bonus 1](units/train-hf-environment), [Unit 5](units/unit5-ml-agents) |
| PPO from scratch | [Unit 8.1](units/unit8a-ppo-from-scratch) |
| Asynchronous PPO (APPO) | [Unit 8.2](units/unit8b-sample-factory-vizdoom) |
| Multi-agent RL (POCA, self-play) | [Unit 7](units/unit7-multi-agent) |
| TQC + HER | [Unit 6](units/unit6-a2c-robotics) |
| Offline RL (Decision Transformer, inference only) | [Offline RL](units/offline-rl) |

## How to reproduce

| unit | folder | notebooks |
|---|---|---|
| 1: PPO | [`unit1-ppo-lunarlander`](units/unit1-ppo-lunarlander) | [`lunarlander.ipynb`](units/unit1-ppo-lunarlander/lunarlander.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit1-ppo-lunarlander/lunarlander.ipynb)<br>[`lunarlander_ppoipynb.ipynb`](units/unit1-ppo-lunarlander/lunarlander_ppoipynb.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit1-ppo-lunarlander/lunarlander_ppoipynb.ipynb) |
| Bonus 1: Huggy | [`train-hf-environment`](units/train-hf-environment) | [`training_Huggy.ipynb`](units/train-hf-environment/training_Huggy.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/train-hf-environment/training_Huggy.ipynb) |
| 2: Q-learning | [`unit2-q-learning`](units/unit2-q-learning) | [`q_learning.ipynb`](units/unit2-q-learning/q_learning.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit2-q-learning/q_learning.ipynb) |
| 3: DQN, Atari | [`unit3-dqn-atari`](units/unit3-dqn-atari) | [`atari_invaderts.ipynb`](units/unit3-dqn-atari/atari_invaderts.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit3-dqn-atari/atari_invaderts.ipynb) |
| 4: REINFORCE | [`unit4-reinforce`](units/unit4-reinforce) | [`reinforce_agent.ipynb`](units/unit4-reinforce/reinforce_agent.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit4-reinforce/reinforce_agent.ipynb) |
| 5: ML-Agents | [`unit5-ml-agents`](units/unit5-ml-agents) | [`snowball_target.ipynb`](units/unit5-ml-agents/snowball_target.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit5-ml-agents/snowball_target.ipynb)<br>[`snowball_pyramid.ipynb`](units/unit5-ml-agents/snowball_pyramid.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit5-ml-agents/snowball_pyramid.ipynb) |
| 6: Robotics (A2C, TQC+HER) | [`unit6-a2c-robotics`](units/unit6-a2c-robotics) | [`a2c_robot_training.ipynb`](units/unit6-a2c-robotics/a2c_robot_training.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit6-a2c-robotics/a2c_robot_training.ipynb)<br>[`tqc_her_pick_and_place.ipynb`](units/unit6-a2c-robotics/tqc_her_pick_and_place.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit6-a2c-robotics/tqc_her_pick_and_place.ipynb) |
| 7: Multi-agent | [`unit7-multi-agent`](units/unit7-multi-agent) | [`ai_vs_ai.ipynb`](units/unit7-multi-agent/ai_vs_ai.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit7-multi-agent/ai_vs_ai.ipynb) |
| 8.1: PPO from scratch | [`unit8a-ppo-from-scratch`](units/unit8a-ppo-from-scratch) | [`ppo_implementation.ipynb`](units/unit8a-ppo-from-scratch/ppo_implementation.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit8a-ppo-from-scratch/ppo_implementation.ipynb) |
| 8.2: Sample Factory, VizDoom | [`unit8b-sample-factory-vizdoom`](units/unit8b-sample-factory-vizdoom) | [`vizDoom.ipynb`](units/unit8b-sample-factory-vizdoom/vizDoom.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/unit8b-sample-factory-vizdoom/vizDoom.ipynb) |
| Offline RL | [`offline-rl`](units/offline-rl) | [`decision_transformer.ipynb`](units/offline-rl/decision_transformer.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elliemci/deep-rl/blob/main/units/offline-rl/decision_transformer.ipynb) |

* The notebooks install their own packages in Colab. Training needs a GPU runtime for the larger tasks.
* Many were written with Google Drive mounted: change the `drive` / `%cd` cells to your own folder.
* Cells that publish to the Hugging Face Hub use my repository names: change `repo_id` before running them.
* The Unity ML-Agents and VizDoom notebooks need Linux.
* [`NOTEBOOK_STATUS.md`](NOTEBOOK_STATUS.md) records how each notebook was checked.

Repository checks (`requirements/test.txt` covers only these):

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements/test.txt
pytest -m "not smoke and not network"
```

## Credits and licence

This repository is licensed under [Apache-2.0](LICENSE). The notebooks are adapted from
[huggingface/deep-rl-class](https://github.com/huggingface/deep-rl-class) (Apache-2.0). Course images are hotlinked from the
Hugging Face Deep RL Course and are not covered by this licence. The Pyramids image is hotlinked from
[Unity ML-Agents](https://github.com/Unity-Technologies/ml-agents/blob/release_22/LICENSE.md) (Apache-2.0, copyright Unity Technologies).
