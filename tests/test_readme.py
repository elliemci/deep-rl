"""The root README (offline): every agent is in the gallery, course images are labelled, notebook links point at main."""
import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text()
AGENTS = """Reinforce-CartPole Reinforce-PixelCopter a2c-PandaPickAndPlace-v3 a2c-PandaReachDense-v3
deadly_corridor_experiment doom_health_gathering_supreme dqn-SpaceInvadersNoFrameskip-v4 poca-SoccerTwos ppo-Huggy
ppo-LunarLander-v1 ppo-LunarLander-v2 ppo-LunarLander-v3 ppo-Pyramids ppo-Snowball-Target
q-FrozenLake-v1-4x4-noSlippery q-Taxi-v3-noRainy tqc-PandaPickAndPlace-v3""".split()
CARDS = re.findall(r"<td\b.*?</td>", README, re.S)
COLAB = "https://colab.research.google.com/github/elliemci/deep-rl/blob/"


EXTRA = ["ppo-LunarLander-v1", "ppo-LunarLander-v3"]   # text links inside the ppo-LunarLander-v2 card
MODEL = r'<a href="https://huggingface\.co/elliemci/([^"/]+)">'


def test_gallery_covers_every_agent():
    badged = [re.search(MODEL + "<img", c).group(1) for c in CARDS]
    assert sorted(badged + EXTRA) == sorted(AGENTS)
    lunar = [c for c in CARDS if "<code>ppo-LunarLander-v2</code>" in c]
    assert len(lunar) == 1 and set(EXTRA) <= set(re.findall(MODEL, lunar[0]))


def test_every_card_has_environment_and_source():
    for c in CARDS:
        assert re.search(r"<b>[^<]+</b>", c) and "Source: <a href=" in c, c[:80]


def test_every_gif_is_used():
    docs = README + "".join(p.read_text() for p in (ROOT / "units").glob("*/README.md"))
    unused = [p.name for p in (ROOT / "assets/gifs").glob("*.gif") if f"assets/gifs/{p.name}" not in docs]
    assert not unused


def test_preview_images_carry_the_badge():
    previews = [c for c in CARDS if "course-images" in c or "Unity-Technologies" in c]
    assert len(previews) == 3
    for c in previews:
        assert 'alt="environment preview, not my agent"' in c and "img.shields.io" in c
    assert README.count("course-images/resolve") == 2, "course images only inside labelled cards"


def test_unity_image_is_credited():
    for text in [c for c in CARDS if "docs/images/pyramids.png" in c] + [(ROOT / "units/unit5-ml-agents/README.md").read_text()]:
        assert "docs/images/pyramids.png" in text and "Unity ML-Agents" in text and "Apache-2.0" in text


def test_colab_links_cover_all_notebooks_on_main():
    links = re.findall(re.escape(COLAB) + r"([^)\s\"]+)", README)
    assert all(x.startswith("main/") for x in links)
    assert sorted(x[len("main/"):] for x in links) == sorted(
        p.relative_to(ROOT).as_posix() for p in (ROOT / "units").glob("*/*.ipynb"))


def test_notebooks_only_reference_main_branch():
    bad = []
    for p in (ROOT / "units").glob("*/*.ipynb"):
        src = "\n".join(c.source for c in nbformat.read(p, as_version=4).cells)
        refs = re.findall(r"elliemci/deep-rl/(?:blob|tree)/([^\s)\"']+)", src)
        refs += re.findall(r"""REPO_BRANCH\s*=\s*["']([^"']+)""", src)
        bad += [f"{p.name}: {r}" for r in refs if r.split("/")[0] != "main"]
    assert not bad, bad
