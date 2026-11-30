#!/usr/bin/env python3
"""Smoke-run the PPO script of Unit 8.1 on the CPU with a tiny budget, without touching the repo or the Hub.

    python scripts/smoke_ppo.py                         # the code in the notebook's `%%writefile ppo.py` cell
    python scripts/smoke_ppo.py --script path/to/ppo.py --keep out/

`ppo.py` always publishes when it finishes, so the Hub calls are replaced by local fakes (and HF_HUB_OFFLINE=1 with an
empty HF_HOME is set, in case a call slips through). W&B is stubbed, and TensorBoard too if it is not installed.
The vector env reset is seeded here (the script does not seed it), so two runs of the same maths give the same weights:
compare the printed SHA-256 before and after a refactor.
Needs: torch, gymnasium[box2d], huggingface_hub, wasabi, imageio, imageio-ffmpeg.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "units/unit8a-ppo-from-scratch/ppo_implementation.ipynb"
ARGS = ["--track", "False", "--cuda", "False", "--total-timesteps", "4096", "--num-envs", "4", "--num-steps", "128",
        "--eval-episodes", "2", "--repo-id", "smoke/ppo"]


def notebook_script():
    cells = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"] if c["cell_type"] == "code"]
    found = [c for c in cells if c.startswith("%%writefile ppo.py")]
    if len(found) != 1:
        sys.exit(f"expected one '%%writefile ppo.py' cell, found {len(found)}")
    return found[0].split("\n", 1)[1]


def child(script, out):
    """Install the fakes, then run the script as __main__ (in a separate process, in a temporary folder)."""
    import runpy
    import types

    import gymnasium as gym
    import huggingface_hub
    import torch

    class FakeApi:
        def create_repo(self, **kwargs):
            return "fake://smoke"

    def fake_upload_folder(folder_path, **kwargs):
        for name in ("model.pt", "results.json", "replay.mp4", "README.md"):
            shutil.copy(Path(folder_path) / name, out / name)
        return "fake://smoke"

    huggingface_hub.HfApi, huggingface_hub.upload_folder = FakeApi, fake_upload_folder
    sys.modules["wandb"] = types.ModuleType("wandb")
    try:
        import torch.utils.tensorboard  # noqa: F401
    except ImportError:
        stub = types.ModuleType("torch.utils.tensorboard")
        stub.SummaryWriter = lambda *a, **k: types.SimpleNamespace(
            add_text=lambda *a, **k: None, add_scalar=lambda *a, **k: None, close=lambda: None)
        sys.modules["torch.utils.tensorboard"] = stub

    reset = gym.vector.SyncVectorEnv.reset
    gym.vector.SyncVectorEnv.reset = lambda self, *, seed=None, options=None: reset(
        self, seed=1 if seed is None else seed, options=options)
    torch.set_num_threads(1)
    sys.argv = [str(script), *ARGS]
    runpy.run_path(str(script), run_name="__main__")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--script", type=Path, help="run this file instead of the notebook cell")
    ap.add_argument("--keep", type=Path, help="copy model.pt, results.json, replay.mp4 and README.md to this folder")
    ap.add_argument("--child", nargs=2, type=Path, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        return child(*a.child)

    with tempfile.TemporaryDirectory(prefix="smoke_ppo_") as tmp:
        work = Path(tmp)
        out = work / "out"
        out.mkdir()
        script = work / "ppo.py"
        script.write_text(a.script.read_text() if a.script else notebook_script())
        env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HOME=str(work / "hf"), HF_TOKEN="", WANDB_MODE="disabled",
                   SDL_VIDEODRIVER="dummy", PYTHONWARNINGS="ignore")
        run = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--child", str(script), str(out)],
                             cwd=work, env=env, capture_output=True, text=True, timeout=900)
        if run.returncode or not (out / "model.pt").exists():
            print((run.stdout + run.stderr)[-3000:])
            sys.exit("FAIL: ppo.py did not finish")

        import torch
        weights = torch.load(out / "model.pt", map_location="cpu")
        digest = hashlib.sha256()
        for key in sorted(weights):
            digest.update(key.encode() + weights[key].numpy().tobytes())
        episodes = run.stdout.count("episodic_return=")
        print(f"PASS: {episodes} training episodes finished; evaluation: {(out / 'results.json').read_text()}")
        print(f"weights sha256: {digest.hexdigest()}")
        if a.keep:
            shutil.copytree(out, a.keep, dirs_exist_ok=True)


if __name__ == "__main__":
    main()
