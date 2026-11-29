"""Model cards built by scripts/update_model_cards.py (offline: nothing is read from or sent to the Hub)."""
import importlib.util
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("update_model_cards", ROOT / "scripts/update_model_cards.py")
umc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(umc)

UNITY = {"ppo-Huggy": "Huggy", "ppo-Snowball-Target": "SnowballTarget", "ppo-Pyramids": "Pyramids",
         "poca-SoccerTwos": "SoccerTwos"}
COURSE_IMAGES = "huggingface-deep-rl-course/course-images"


def test_all_unity_models_have_a_card():
    assert set(UNITY) <= set(umc.CARDS)


REBUILT = sorted(n for n, c in umc.CARDS.items() if not c.get("keep_header"))


@pytest.mark.parametrize("name", REBUILT)
def test_card_builds(name):
    meta, body = umc.split_card(umc.build(umc.CARDS[name]))
    assert meta["library_name"] and meta["model-index"][0]["results"][0]["metrics"]
    assert "github.com/elliemci/deep-rl" in body
    assert not re.search(r"\{(repo|github|GITHUB|OWNER)\}", body), "unfilled placeholder"
    for path in umc.CARDS[name]["files"].values():
        assert path.exists(), path


@pytest.mark.parametrize("name,env", sorted(UNITY.items()))
def test_unity_card_keeps_hub_metadata(name, env):
    meta, body = umc.split_card(umc.build(umc.CARDS[name]))
    assert meta["library_name"] == "ml-agents"
    assert {env, f"ML-Agents-{env}"} <= set(meta["tags"])
    assert "training_status.json" in body
    assert f'--repo-id="elliemci/{name}"' in body


@pytest.mark.parametrize("name", sorted(set(UNITY) - {"poca-SoccerTwos"}))
def test_course_images_are_hotlinked_and_labelled(name):
    card = umc.CARDS[name]
    assert COURSE_IMAGES in card["body"] and "Course illustration, not my agent" in card["body"]
    assert not card["files"], "course images must not be uploaded"
    assert "currently hangs on model search, so no replay is available" in card["body"]
    assert "huggingface.co/spaces/" not in card["body"], "no link to a viewer that does not work"


@pytest.mark.parametrize("name", sorted(UNITY))
def test_unity_metric_values_are_numbers(name):
    meta, _ = umc.split_card(umc.build(umc.CARDS[name]))
    for metric in meta["model-index"][0]["results"][0]["metrics"]:
        assert isinstance(metric["value"], (int, float)), metric


def test_soccer_card_uses_own_replay_and_working_viewer():
    body = umc.CARDS["poca-SoccerTwos"]["body"]
    assert "(replay.gif)" in body and COURSE_IMAGES not in body
    assert "https://huggingface.co/spaces/unity/ML-Agents-SoccerTwos" in body


def test_metadata_is_valid_yaml_roundtrip():
    for name in REBUILT:
        card = umc.CARDS[name]
        front = umc.build(card).split("---\n")[1]
        assert yaml.safe_load(front)["tags"] == card["tags"], name
