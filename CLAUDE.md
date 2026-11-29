## Location
- Repo: ~/code/deep-rl  →  github.com/elliemci/deep-rl (public)
- Models: huggingface.co/elliemci (16 agents from the course + tqc-PandaPickAndPlace-v3)
- Original Colab work and training runs: Ellie's synced Google Drive, folder ColabNotebooks/DeepRL
  (read-only; never write the full path, it contains her email)
- Training happens in Colab (GPU); this Mac is an Intel 2017 MacBook Pro, so no local GPU training
  and no heavy Unity/WebGL work.

## Goal
A clean public portfolio of my Hugging Face Deep RL Course work: one folder per unit, a README
gallery with a GIF and HF link for every agent, honest results, and my own work clearly separated
from the course material.

## Context
- Course: huggingface.co/learn/deep-rl-course. Notebooks come from huggingface/deep-rl-class.
- My work beyond the course so far: Optuna/RL-Zoo tuning for SpaceInvaders DQN, PPO from scratch:
  CleanRL, retrained to 239.4 ± 31.5; TQC+HER for PandaPickAndPlace - 44.2% success at 2M steps, 500 episodes; 
  the course's A2C 3%, 100 episodes; the extra VizDoom deadly_corridor scenario, and the gymnasium/LunarLander-v3 migration fixes.
- Not my work: the BeamRider agent (pretrained download), the course images.
- Unity web viewers: only SoccerTwos works; Huggy, Pyramids and SnowballTarget hang.
- Status of each notebook: NOTEBOOK_STATUS.md.

## Skills (tools to use)
- gh (PRs, checks, issues), hf CLI / huggingface_hub (read-only unless approved), ffmpeg + gifsicle
  (scripts/make_gifs.sh), nbformat / nbdime (notebooks), pytest (tests/), scripts/update_model_cards.py.
- Local Python environment: venv/ activate with source venv/bin/activate

## Done when
- [x] Root README: gallery for every agent (GIF or labelled course preview, algorithm, result, HF link),
      "My work beyond the course" and "Course material" sections, how to reproduce.
- [x] Every unit folder has a README (goal, algorithm, results, GIF, HF link, how to run).
- [ ] All HF model cards in the same format, numbers sourced from files, linked back to GitHub.
- [x] "My changes vs course" backed by a notebook diff for each unit that claims changes.
- [x] CI green on main; repo < 30 MB; personal-info scan clean.
- [ ] Remaining ideas recorded as GitHub issues (TQC beyond 2M, normalize experiment).

# Working rules for this repo (elliemci/deep-rl)

## Git and GitHub
- One branch + PR per task, branched from up-to-date main. Never commit to main directly.
- Push the branch and stop; Ellie opens, reviews and merges PRs.
- CI (`pytest -m "not smoke and not network"`) must pass. Before pushing, run it in a fresh
  clone/venv from requirements/test.txt only, so nothing passes just because a file exists locally.
- Commits: no files > 5 MB; GIFs only in assets/gifs/, <= 1.5 MB each; no models, checkpoints,
  buffers, videos, wandb/logs, venvs, recordings/.

## Privacy
- Never commit personal paths, the Google Drive path, email addresses or tokens.
  Personal-info scan patterns come from the PRIVATE_PATTERNS env/CI secret, never hard-coded.
- Never paste or ask for tokens in chat.

## Google Drive and Hugging Face
- Google Drive is read-only for you: read training results there, never write or delete.
- No pushes to the Hugging Face Hub without Ellie's explicit OK. Model cards: dry run first
  (scripts/update_model_cards.py), Ellie runs --push herself.

## Results and claims
- Every number in READMEs or cards comes from a file (eval json/npz, training_status.json, logs);
  say which. If it isn't recorded, write "not recorded". Never estimate or invent metrics.
- Course material (notebooks, images) is credited to the Hugging Face Deep RL Course and clearly
  separated from Ellie's own work. Course images are hotlinked and labelled "not my agent".
- "My changes vs course" only from an actual diff against the official notebooks.

## Notebooks
- Outputs stripped of widgets, pip logs and outputs > 200 KB; code changes in separate commits
  from hygiene; NOTEBOOK_STATUS.md tracks what needs a Colab run.
- Colab notebooks clone from main (REPO_BRANCH and Colab badges point to main before merge).
