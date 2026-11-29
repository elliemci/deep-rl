"""Unit READMEs (offline): one per unit, same sections, notebooks linked on main, diff evidence committed."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
UNITS = sorted(p for p in (ROOT / "units").iterdir() if p.is_dir() and any(p.glob("*.ipynb")))
SECTIONS = ["Goal", "Algorithm", "Course baseline", "My changes vs course", "Results", "Preview",
            "Hugging Face models", "How to run"]
COLAB = "https://colab.research.google.com/github/elliemci/deep-rl/blob/main/"
PRIVATE = re.compile(r"/content/|MyDrive|drive\.mount|[\w.+-]+@[\w-]+\.[a-z]{2,}")


def section(text, name):
    return re.search(rf"^## {name}\n(.*?)(?=^## |\Z)", text, re.M | re.S).group(1).strip()


@pytest.fixture(params=UNITS, ids=lambda p: p.name)
def unit(request):
    return request.param


def test_sections_in_order_and_filled(unit):
    text = (unit / "README.md").read_text()
    assert re.findall(r"^## (.+)$", text, re.M) == SECTIONS
    assert all(section(text, s) for s in SECTIONS)


def test_colab_badge_for_every_notebook(unit):
    links = re.findall(re.escape(COLAB) + r"([^)\s]+)", (unit / "README.md").read_text())
    assert sorted(links) == sorted(p.relative_to(ROOT).as_posix() for p in unit.glob("*.ipynb"))


def test_gif_paths_exist(unit):
    for target in re.findall(r"\]\(([^)]+\.gif)\)", (unit / "README.md").read_text()):
        if not target.startswith("http"):
            assert (unit / target).is_file(), target


def test_changes_section_links_the_diff(unit):
    assert "(results/course_diff.md)" in section((unit / "README.md").read_text(), "My changes vs course")
    assert (unit / "results/course_diff.md").is_file()


def test_diff_covers_every_notebook_without_private_lines(unit):
    diff = (unit / "results/course_diff.md").read_text()
    assert all(f"## `{p.name}`" in diff for p in unit.glob("*.ipynb"))
    assert not PRIVATE.search(diff), PRIVATE.search(diff).group(0)


def test_course_baseline_cites_a_source(unit):
    assert re.search(r"\]\(https://github\.com/huggingface/", section((unit / "README.md").read_text(), "Course baseline"))
