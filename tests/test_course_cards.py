"""Cards that keep the Hub's YAML header (offline). tests/fixtures/model_cards/ holds a copy of each current header."""
import importlib.util
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("update_model_cards", ROOT / "scripts/update_model_cards.py")
umc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(umc)

UNIT = {
    "ppo-LunarLander-v2": "unit1-ppo-lunarlander", "ppo-LunarLander-v3": "unit1-ppo-lunarlander",
    "q-FrozenLake-v1-4x4-noSlippery": "unit2-q-learning", "q-Taxi-v3-noRainy": "unit2-q-learning",
    "dqn-SpaceInvadersNoFrameskip-v4": "unit3-dqn-atari",
    "Reinforce-CartPole": "unit4-reinforce", "Reinforce-PixelCopter": "unit4-reinforce",
    "a2c-PandaReachDense-v3": "unit6-a2c-robotics", "a2c-PandaPickAndPlace-v3": "unit6-a2c-robotics",
    "ppo-LunarLander-v1": "unit8a-ppo-from-scratch", "ppo-LunarLander-v2-cleanRL": "unit8a-ppo-from-scratch",
    "doom_health_gathering_supreme": "unit8b-sample-factory-vizdoom",
    "deadly_corridor_experiment": "unit8b-sample-factory-vizdoom",
}
OTHERS = {"ppo-Huggy", "ppo-Snowball-Target", "ppo-Pyramids", "poca-SoccerTwos", "tqc-PandaPickAndPlace-v3"}
SECTIONS = ["Task", "Algorithm", "Results", "Training", "Usage", "Code"]


def header(name):
    return (ROOT / f"tests/fixtures/model_cards/{name}.yml").read_text()


def built(name):
    return umc.build(umc.CARDS[name], header(name) + "\n# old text\nTODO: Add your code\n")


def test_every_agent_has_a_card():
    assert set(umc.CARDS) == set(UNIT) | OTHERS


@pytest.mark.parametrize("name", sorted(UNIT))
def test_header_is_kept_byte_for_byte_and_old_text_dropped(name):
    card = built(name)
    assert card.startswith(header(name))
    assert card[len(header(name)):] == umc.CARDS[name]["body"]
    assert "old text" not in card and "TODO" not in card


@pytest.mark.parametrize("name", sorted(UNIT))
def test_changed_metric_or_missing_header_aborts(name):
    value = yaml.safe_load(header(name).split("---\n")[1])["model-index"][0]["results"][0]["metrics"][0]["value"]
    with pytest.raises(ValueError):
        umc.build(umc.CARDS[name], header(name).replace(value, "1.00 +/- 2.00"))
    with pytest.raises(ValueError):
        umc.build(umc.CARDS[name], "# no header\n")
    with pytest.raises(ValueError):
        umc.build(umc.CARDS[name])


@pytest.mark.parametrize("name", sorted(UNIT))
def test_card_format(name):
    card, body = umc.CARDS[name], umc.CARDS[name]["body"]
    prose = re.sub(r"```.*?```", "", body, flags=re.S)
    assert re.findall(r"^## (.+)$", prose, re.M) == SECTIONS
    assert card["env"] in body.split("## Task")[0] + body.split("## Task")[1].split("## ")[0]
    assert f"github.com/elliemci/deep-rl/tree/main/units/{UNIT[name]})" in body
    assert (ROOT / "units" / UNIT[name]).is_dir()
    results = body.split("## Results")[1].split("## Training")[0]
    assert "source" in results
    assert card["expect"].replace("+/-", "±") in results
    assert "huggingface.co/learn/deep-rl-course/unit" in body
    assert not re.search(r"TODO|\.\.\.|\{[a-zA-Z_]+\}\)|None\b.*\|", prose)


@pytest.mark.parametrize("name", sorted(UNIT))
def test_media(name):
    card = umc.CARDS[name]
    video = "ppo-lunarlander-step_0_500.mp4" if name == "ppo-LunarLander-v3" else "replay.mp4"
    body = card["body"]
    assert re.findall(r"!\[[^\]]*\]\(([^)]*)\)", body) == ["replay.gif"]  # one clip per card
    assert not re.search(r"<(video|img|source|iframe)\b", body)
    assert f"Full replay video: [{video}](https://huggingface.co/elliemci/{name}/blob/main/{video})" in body
    assert card["files"] == {"replay.gif": ROOT / f"assets/gifs/{name}.gif"} and card["files"]["replay.gif"].exists()


@pytest.mark.parametrize("name", sorted(UNIT))
def test_links_point_at_this_repo_and_local_files_exist(name):
    body = umc.CARDS[name]["body"]
    for path in re.findall(r"github\.com/elliemci/deep-rl/(?:blob|tree)/main/([^)\s\"]+)", body):
        assert (ROOT / path).exists(), path
    assert set(re.findall(r'"(elliemci/[^"]+)"', body)) <= {f"elliemci/{name}"}


@pytest.mark.parametrize("name", sorted(UNIT))
def test_python_snippets_compile(name):
    for code in re.findall(r"```python\n(.*?)```", umc.CARDS[name]["body"], re.S):
        compile(code, name, "exec")


@pytest.mark.parametrize("name", ["ppo-LunarLander-v1", "ppo-LunarLander-v2", "ppo-LunarLander-v2-cleanRL"])
def test_lunarlander_names_state_the_environment(name):
    assert "The environment is **LunarLander-v3**" in umc.CARDS[name]["body"]


def test_repo_copy_of_v1_card_matches_the_script():
    copy = (ROOT / "units/unit8a-ppo-from-scratch/model_card_ppo-LunarLander-v1.md").read_text()
    assert copy == built("ppo-LunarLander-v1")


@pytest.mark.parametrize("argv", [["--all", "--push"], [], ["ppo-LunarLander-v1", "--all"]])
def test_bad_arguments_are_refused(argv):
    with pytest.raises(SystemExit) as error:
        umc.main(argv)
    assert error.value.code == 2
