#!/usr/bin/env python
"""Update the README (model card) of one of my Hugging Face models. DRY RUN BY DEFAULT.

    python scripts/update_model_cards.py tqc-PandaPickAndPlace-v3            # print diff + files, change nothing
    python scripts/update_model_cards.py tqc-PandaPickAndPlace-v3 --push     # really upload (needs a write token)
    python scripts/update_model_cards.py --all --out DIR                      # dry run of every card, saved to DIR

Only models listed in CARDS are supported. Numbers are written out here (ML-Agents and TQC) or in course_cards.py (the
other agents), and each card names its source. Two kinds of card:
* ML-Agents and TQC: REBUILT FROM SCRATCH (YAML header and text).
* course_cards.py: the Hub's YAML header (library_name, tags, model-index) is KEPT BYTE FOR BYTE and only the text below it
  is replaced. The build stops if the header's mean_reward is not the one the text quotes (the model was pushed again).
`huggingface_sb3.package_to_hub` / `rl_zoo3.push_to_hub` overwrite README.md with a generic card every time they run, so run
this after every model push. A dry run reads the public card anonymously (no token is used).
`--push` uses the token from `huggingface-cli login` / HF_TOKEN and uploads, in ONE commit: README.md and the
extra files listed per card. It changes a public page, so look at the dry run first.
"""
import argparse
import difflib
import io
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from course_cards import CARDS as COURSE_CARDS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OWNER = "elliemci"
GITHUB = "https://github.com/elliemci/deep-rl"

TQC_BODY = """
# **TQC + HER** agent playing **PandaPickAndPlace-v3**

![replay](replay.gif)

A [TQC](https://arxiv.org/abs/2005.04269) agent with [Hindsight Experience Replay](https://arxiv.org/abs/1707.01495) trained with
[SB3-Contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib) through the
[RL-Zoo](https://github.com/DLR-RM/rl-baselines3-zoo) on the sparse-reward robot task
[`PandaPickAndPlace-v3`](https://panda-gym.readthedocs.io/) (panda-gym 3, gymnasium).
It is a "beyond the course" follow-up to Unit 6 of the Hugging Face Deep RL Course, where an A2C agent never learned this task.
**The task is not solved:** after 2M steps the agent succeeds in a bit under half of the episodes.

## Results

Deterministic actions, fixed evaluation seed, training seed 0. Success is `info["is_success"]` on the last step of the episode.
The published model is the run after **2,000,000 training steps** (resumed from checkpoints after disconnects), evaluated on **500 episodes**:
**44.2% success, mean reward -30.86 +/- 21.70, mean episode length 31.3** (95% interval on the success rate about +/- 4.4 points).

| agent | steps | evaluation episodes | success rate | mean reward +/- std | mean episode length |
|---|---|---|---|---|---|
| [A2C (Unit 6)](https://huggingface.co/elliemci/a2c-PandaPickAndPlace-v3) | ~1M | 100 | 3% | -48.50 +/- 8.53 | 48.5 |
| TQC + HER (this model) | 2M | 100 | 45% | -30.41 +/- 21.89 | 30.9 |
| TQC + HER (earlier checkpoint of this run) | 1M | 500 | 37.8% | -34.06 +/- 20.68 | 34.4 |
| **TQC + HER (this model)** | **2M** | **500** | **44.2%** | **-30.86 +/- 21.70** | 31.3 |

Compare A2C and TQC on the two 100-episode rows (there is no 500-episode A2C evaluation), and 1M vs 2M on the two 500-episode rows.
From 1M to 2M the gain is about 6 points, with an interval of similar size: "slightly better" is what the data supports. One training seed only.
`results.json` in this repo is the 10-episode check that `package_to_hub` runs when uploading, not these numbers.

![evaluation success during training](eval_curve.png)

Success rate over 20 evaluation episodes every 50k steps. The run was resumed at 0.9M, 1.0M and 1.8M (dotted lines); the 1.85M point is taken from the resumed run.
Averages per half-million steps: 17.5%, 36.5%, 41.5%, 54%. Individual points are very noisy, and the 500-episode evaluation at 2M (44.2%) is below the 54% average
of the last half-million of training evaluations; I have not investigated why.
The raw data and the plotting script are in the [GitHub repo]({github}/tree/main/units/unit6-a2c-robotics/results).

## Training

* Hyperparameters: RL-Zoo `tqc.yml` "her-defaults" (the entry used by `PandaPickAndPlace-v1` there), registered unchanged under the v3 id:
  `MultiInputPolicy`, `HerReplayBuffer(goal_selection_strategy="future", n_sampled_goal=4)`, buffer 1M, batch 2048, gamma 0.95, lr 1e-3, tau 0.05,
  net `[512, 512, 512]`, 2 critics, 2M steps in total, no observation normalization.
* Versions: rl_zoo3 2.9.2, sb3-contrib 2.9.2, stable-baselines3 2.9.2, panda-gym 3.0.7, gymnasium 1.0.0.
* Code, config and the Colab notebook: [{github}/tree/main/units/unit6-a2c-robotics]({github}/tree/main/units/unit6-a2c-robotics).

## Usage

```python
import gymnasium as gym, panda_gym
from huggingface_sb3 import load_from_hub
from sb3_contrib import TQC
from stable_baselines3.common.vec_env import DummyVecEnv

path = load_from_hub("elliemci/tqc-PandaPickAndPlace-v3", "tqc-PandaPickAndPlace-v3.zip")
env = DummyVecEnv([lambda: gym.make("PandaPickAndPlace-v3")])
model = TQC.load(path, env=env)            # HerReplayBuffer needs an env at load time

obs = env.reset()
for _ in range(50):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, info = env.step(action)
```
""".replace("{github}", GITHUB)

NO_VIEWER = """
## Watch the agent play

The Hugging Face browser demo for this environment currently hangs on model search, so no replay is available.
"""
IMAGES = "https://huggingface.co/datasets/huggingface-deep-rl-course/course-images/resolve/main/en"
VERSIONS = "ML-Agents 1.2.0.dev0, PyTorch {} (`run_logs/training_status.json` metadata)"


def course_image(path, env):
    """Hotlinked course picture, always labelled: it is not a replay of the model."""
    return (f"![{env}: course illustration, not my agent]({IMAGES}/{path})\n\n"
            "*Course illustration, not my agent (image from the Hugging Face Deep RL Course).*")


def unity_body(algo, env, media, intro, results, training, unit_dir, run_id, watch=""):
    run_id = f'"{run_id}"' if " " in run_id else run_id
    return f"""
# **{algo}** agent playing **{env}**

{media}

{intro}

## Results

{results}

## Training

{training}
* Full config: `configuration.yaml` in this repo. Notebook and notes:
  [GitHub]({GITHUB}/tree/main/units/{unit_dir}).
{watch}
## Download

```bash
mlagents-load-from-hf --repo-id="{OWNER}/{{repo}}" --local-dir="./downloads"
```

## Resume training

```bash
mlagents-learn <your_configuration_file_path.yaml> --run-id={run_id} --resume
```
"""


HUGGY_BODY = unity_body(
    "PPO", "Huggy", course_image("notebooks/unit-bonus1/huggy-cover.jpeg", "Huggy"),
    """A [PPO](https://arxiv.org/abs/1707.06347) agent trained with the
[Unity ML-Agents](https://github.com/Unity-Technologies/ml-agents) toolkit on **Huggy**, where a dog learns to fetch a stick, as the
[Bonus Unit 1](https://huggingface.co/learn/deep-rl-course/unitbonus1/introduction) project of the Hugging Face Deep RL Course.""",
    """| | |
|---|---|
| Steps trained | 2,000,007 (`max_steps` 2M) |
| Mean reward at the final checkpoint | **3.79** |
| Range over the 11 recorded checkpoints | 3.55 to 4.14 |

Source: `run_logs/training_status.json`; `max_steps` from `configuration.yaml`. These are training-time mean rewards from the
stochastic policy, **not** a separate evaluation. Evaluation of the final model: not recorded.""",
    f"""* Trainer `ppo`, behaviour `Huggy`, run id `Huggy`, 1 environment. {VERSIONS.format("2.8.0")}.
* Hyperparameters: batch 2048, buffer 20480, learning rate 3e-4 (linear), beta 5e-3, epsilon 0.2, lambda 0.95, 3 epochs,
  network 3 x 512 with observation normalization, gamma 0.995, time horizon 1000.""",
    "train-hf-environment", "Huggy", watch=NO_VIEWER)

SNOWBALL_BODY = unity_body(
    "PPO", "SnowballTarget", course_image("unit7/snowballtarget.gif", "SnowballTarget"),
    """A [PPO](https://arxiv.org/abs/1707.06347) agent trained with the
[Unity ML-Agents](https://github.com/Unity-Technologies/ml-agents) toolkit on **SnowballTarget**, where the agent throws snowballs at
targets, as a [Unit 5](https://huggingface.co/learn/deep-rl-course/unit5/introduction) project of the Hugging Face Deep RL Course.""",
    """| | |
|---|---|
| Steps trained | 4,059,440 (the run stopped at 4.06M of `max_steps` 5M) |
| Mean reward at the final checkpoint | not recorded (`reward: null`) |
| Last recorded mean reward, at 3,999,976 steps | **28.82** |

Source: `run_logs/training_status.json`; `max_steps` from `configuration.yaml`. The reward is a training-time mean from the
stochastic policy, **not** a separate evaluation, and it belongs to an earlier checkpoint than the final model.
The run was resumed several times (7 TensorBoard event files in `SnowballTarget/`).""",
    f"""* Trainer `ppo`, behaviour `SnowballTarget`, run id `SnowballTarget1`, 1 environment. {VERSIONS.format("2.2.2")}.
* Hyperparameters: batch 128, buffer 2048, learning rate 1e-3 (linear), beta 5e-3, epsilon 0.2, lambda 0.95, 3 epochs,
  network 2 x 256, gamma 0.99, time horizon 64.""",
    "unit5-ml-agents", "SnowballTarget1", watch=NO_VIEWER)

PYRAMIDS_BODY = unity_body(
    "PPO", "Pyramids", course_image("unit7/pyramids.gif", "Pyramids"),
    """A [PPO](https://arxiv.org/abs/1707.06347) agent with [Random Network Distillation](https://arxiv.org/abs/1810.12894) (RND)
curiosity, trained with the [Unity ML-Agents](https://github.com/Unity-Technologies/ml-agents) toolkit on **Pyramids**, where the agent
has to press a button, knock over the pyramid that appears and reach the gold brick, as a
[Unit 5](https://huggingface.co/learn/deep-rl-course/unit5/introduction) project of the Hugging Face Deep RL Course.""",
    """| | |
|---|---|
| Steps trained | 3,000,006 (`max_steps` 3M) |
| Mean reward at the final checkpoint | **1.90** |

Source: `run_logs/training_status.json`; `max_steps` from `configuration.yaml`. This is a training-time mean reward from the
stochastic policy, **not** a separate evaluation. Evaluation of the final model: not recorded.""",
    f"""* Trainer `ppo`, behaviour `Pyramids`, run id `Pyramids Training`, 1 environment. {VERSIONS.format("2.8.0")}.
* Hyperparameters: batch 128, buffer 2048, learning rate 3e-4 (linear), beta 0.01, epsilon 0.2, lambda 0.95, 3 epochs,
  network 2 x 512, time horizon 128.
* Rewards: extrinsic (gamma 0.99, strength 1.0) and RND (gamma 0.99, strength 0.01, learning rate 1e-4).""",
    "unit5-ml-agents", "Pyramids Training", watch=NO_VIEWER)

SOCCER_BODY = unity_body(
    "POCA", "SoccerTwos", "![replay](replay.gif)",
    """A [POCA](https://arxiv.org/abs/2111.05992) (multi-agent PPO-style trainer with a shared critic) team trained with the
[Unity ML-Agents](https://github.com/Unity-Technologies/ml-agents) toolkit on the 2-vs-2 soccer environment **SoccerTwos**, as the
[Unit 7](https://huggingface.co/learn/deep-rl-course/unit7/introduction) project of the Hugging Face Deep RL Course.
The clip is a screen recording of this model playing against itself in the Hugging Face browser viewer.""",
    """| | |
|---|---|
| Steps trained | 11,000,010 (`max_steps` 11M) |
| Self-play ELO at the end | **1531.96** (initial ELO 1200) |

Source: `run_logs/training_status.json`; `max_steps` and initial ELO from `configuration.yaml`.
ELO is measured only against earlier snapshots of this same agent during self-play, so it shows the team improving over
its own history, **not** strength against an outside opponent. There is no per-agent reward to report: the checkpoint
rewards in `training_status.json` are 0.0 in this zero-sum game. Evaluation against a fixed baseline: not recorded.
One training run, resumed several times (6 TensorBoard event files in `SoccerTwos/`).""",
    f"""* Trainer `poca`, behaviour `SoccerTwos`, run id `SoccerTwos1`, 1 environment. {VERSIONS.format("2.3.1")}.
* Hyperparameters: batch 2048, buffer 20480, learning rate 3e-4 (constant), beta 5e-3, epsilon 0.2, lambda 0.95, 3 epochs,
  network 2 x 512, gamma 0.99, time horizon 1000.
* Self-play: `window` 15, `save_steps` 60000, `swap_steps` 3000, `team_change` 300000,
  `play_against_latest_model_ratio` 0.6.""",
    "unit7-multi-agent", "SoccerTwos1",
    watch="""
## Watch the agent play

1. Open <https://huggingface.co/spaces/unity/ML-Agents-SoccerTwos>.
2. Enter `elliemci` and choose `elliemci/poca-SoccerTwos`, then the `SoccerTwos.onnx` file.
3. Click "Watch the agent play".
""")


def unity_card(env, algo, body, metric, repo, extra_tags=(), files=None):
    """`library_name: ml-agents` and the ML-Agents-<env> tag are what the Hub viewer and course checks look for."""
    return dict(
        library="ml-agents",
        tags=[env, "deep-reinforcement-learning", "reinforcement-learning", f"ML-Agents-{env}", *extra_tags],
        body=body.replace("{repo}", repo),
        model_name=algo,
        env=env,
        metrics=[metric],
        files=files or {},
        message="Model card: results with sources, training config, links",
    )


CARDS = {
    "ppo-Huggy": unity_card("Huggy", "PPO", HUGGY_BODY,
                            ("mean_reward", 3.79, "training mean reward at 2,000,007 steps"), "ppo-Huggy"),
    "ppo-Snowball-Target": unity_card("SnowballTarget", "PPO", SNOWBALL_BODY,
                                      ("mean_reward", 28.82, "training mean reward at 3,999,976 steps"),
                                      "ppo-Snowball-Target"),
    "ppo-Pyramids": unity_card("Pyramids", "PPO", PYRAMIDS_BODY,
                               ("mean_reward", 1.90, "training mean reward at 3,000,006 steps"), "ppo-Pyramids",
                               extra_tags=["rnd"]),
    "poca-SoccerTwos": unity_card("SoccerTwos", "POCA", SOCCER_BODY,
                                  ("elo", 1531.96, "self-play ELO (start 1200)"), "poca-SoccerTwos",
                                  extra_tags=["poca", "multi-agent"],
                                  files={"replay.gif": ROOT / "assets/gifs/poca-SoccerTwos.gif"}),
    "tqc-PandaPickAndPlace-v3": dict(
        body=TQC_BODY,
        library="stable-baselines3",
        tags=["PandaPickAndPlace-v3", "deep-reinforcement-learning", "reinforcement-learning", "stable-baselines3",
              "her", "tqc", "panda-gym"],
        model_name="TQC",
        env="PandaPickAndPlace-v3",
        metrics=[("mean_reward", "-30.86 +/- 21.70"), ("success_rate", "44.20")],  # 500 episodes, 2M steps
        files={"eval_curve.png": ROOT / "assets/plots/tqc_eval_curve.png",
               "replay.gif": ROOT / "assets/gifs/tqc-PandaPickAndPlace-v3.gif"},
        message="Model card: results vs A2C, learning curve, usage, links",
    ),
}


CARDS.update(COURSE_CARDS)


def split_card(text):
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
    return (yaml.safe_load(m.group(1)), m.group(2)) if m else ({}, text)


def keep_header(spec, old):
    """The header of the current card, unchanged, followed by the new text."""
    m = re.match(r"^---\n.*?\n---\n", old or "", re.S)
    if not m:
        raise ValueError("the current card has no YAML header to keep")
    meta, _ = split_card(old)
    found = [x["value"] for r in meta["model-index"][0]["results"] for x in r["metrics"] if x["type"] == "mean_reward"]
    if found != [spec["expect"]]:
        raise ValueError(f"model-index mean_reward is {found}, the new text quotes {spec['expect']!r}: check the result files")
    return m.group(0) + spec["body"]


def build(spec, old=None):
    """The new card. `old` (the current card text) is only used, and then required, for cards that keep their header.
    Other cards are built from scratch; a metric is (type, value) or (type, value, display name)."""
    if spec.get("keep_header"):
        return keep_header(spec, old)
    metrics = [{"type": m[0], "value": m[1], "name": m[2] if len(m) > 2 else m[0], "verified": False}
               for m in spec["metrics"]]
    meta = {
        "library_name": spec["library"],
        "tags": spec["tags"],
        "model-index": [{
            "name": spec["model_name"],
            "results": [{
                "task": {"type": "reinforcement-learning", "name": "reinforcement-learning"},
                "dataset": {"name": spec["env"], "type": spec["env"]},
                "metrics": metrics,
            }],
        }],
    }
    front = yaml.safe_dump(meta, sort_keys=False, default_flow_style=False).strip()
    return f"---\n{front}\n---\n{spec['body']}"


def run(name, push, out):
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download  # not needed to build a card (tests)
    spec, repo_id = CARDS[name], f"{OWNER}/{name}"

    token = None if push else False  # a dry run never uses a token
    old = Path(hf_hub_download(repo_id, "README.md", token=token)).read_bytes().decode()
    new = build(spec, old)
    for path in spec["files"].values():
        if not path.exists():
            sys.exit(f"missing local file for upload: {path}")

    diff = "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), "README.md (hub)", "README.md (new)", n=1))
    print(f"=== {repo_id}: README.md diff (- current, + new) ===")
    print(diff)
    print("=== files that would be uploaded in the same commit ===")
    print("  README.md")
    for target, path in spec["files"].items():
        print(f"  {target:16s} <- {path.relative_to(ROOT)} ({path.stat().st_size // 1024} KB)")
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{name}.md").write_text(new)
        (out / f"{name}.diff").write_text(diff)
    if not push:
        print("\nDRY RUN: nothing was changed. Re-run with --push to upload.")
        return
    ops = [CommitOperationAdd("README.md", io.BytesIO(new.encode()))]
    ops += [CommitOperationAdd(n, str(p)) for n, p in spec["files"].items()]
    info = HfApi().create_commit(repo_id, ops, commit_message=spec["message"])
    print("pushed:", info.commit_url)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", choices=sorted(CARDS))
    ap.add_argument("--all", action="store_true", help="dry run of every card")
    ap.add_argument("--push", action="store_true", help="really upload one card (default: dry run)")
    ap.add_argument("--out", type=Path, help="also save each new card and its diff in this folder")
    a = ap.parse_args(argv)
    if bool(a.model) == a.all:
        ap.error("give one model name, or --all")
    if a.all and a.push:
        ap.error("--push works on one model at a time")
    for name in sorted(CARDS) if a.all else [a.model]:
        run(name, a.push, a.out)


if __name__ == "__main__":
    main()
