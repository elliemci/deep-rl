#!/usr/bin/env python3
"""Compare each course-based notebook with its official source and write units/<folder>/results/course_diff.md.

    python scripts/course_diff.py                 # all units (needs internet; downloads are cached in .cache/course)
    python scripts/course_diff.py unit2-q-learning

Only code cells are compared; outputs, metadata, comments, docstrings and formatting are ignored. A line counts as
"not in the course" only if it appears in none of: the official notebook's code cells (current pinned commit and every
earlier revision), code shown in that notebook's markdown, and code blocks on the unit's course pages.
The output is evidence for the hand-written "My changes vs course" sections; it is not that list.
"""
import ast
import json
import re
import sys
import urllib.request
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "course"
COURSE = ("huggingface/deep-rl-class", "dbc53d83582884d06fb2a4b9e388405afdd34b18")
BLOG = ("huggingface/blog", None)   # resolved to the commit that last touched the notebook

# folder -> [(my notebook, (repo, sha), official notebook or None, course page folder or None)]
UNITS = {
    "unit1-ppo-lunarlander": [("lunarlander.ipynb", COURSE, "notebooks/unit1/unit1.ipynb", "unit1"),
                              ("lunarlander_ppoipynb.ipynb", COURSE, "notebooks/unit1/unit1.ipynb", "unit1")],
    "train-hf-environment": [("training_Huggy.ipynb", COURSE, "notebooks/bonus-unit1/bonus-unit1.ipynb", "unitbonus1")],
    "unit2-q-learning": [("q_learning.ipynb", COURSE, "notebooks/unit2/unit2.ipynb", "unit2")],
    "unit3-dqn-atari": [("atari_invaderts.ipynb", COURSE, "notebooks/unit3/unit3.ipynb", "unit3")],
    "unit4-reinforce": [("reinforce_agent.ipynb", COURSE, "notebooks/unit4/unit4.ipynb", "unit4")],
    "unit5-ml-agents": [("snowball_pyramid.ipynb", COURSE, "notebooks/unit5/unit5.ipynb", "unit5"),
                        ("snowball_target.ipynb", COURSE, "notebooks/unit5/unit5.ipynb", "unit5")],
    "unit6-a2c-robotics": [("a2c_robot_training.ipynb", COURSE, "notebooks/unit6/unit6.ipynb", "unit6"),
                           ("tqc_her_pick_and_place.ipynb", None, None, None)],
    "unit7-multi-agent": [("ai_vs_ai.ipynb", None, None, "unit7")],
    "unit8a-ppo-from-scratch": [("ppo_implementation.ipynb", COURSE, "notebooks/unit8/unit8_part1.ipynb", "unit8")],
    "unit8b-sample-factory-vizdoom": [("vizDoom.ipynb", COURSE, "notebooks/unit8/unit8_part2.ipynb", "unit8")],
    "offline-rl": [("decision_transformer.ipynb", BLOG, "notebooks/101_train-decision-transformers.ipynb", None)],
}
FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.S)
SETUP = re.compile(r"drive\.mount|from google\.colab import drive|^%cd|/content\b|MyDrive|^!(apt|pip|apt-get)\b|^%pip")
PRIVATE = re.compile(r"drive|/content|/home/|/Users/|[\w.+-]+@[\w-]+\.\w+", re.I)
MAX_LINES = 6


def fetch(url):
    key = CACHE / re.sub(r"[^A-Za-z0-9._-]+", "_", url)
    if not key.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "course-diff"})
        key.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    return key.read_text()


def api(repo, query):
    return json.loads(fetch(f"https://api.github.com/repos/{repo}/{query}"))


def raw(repo, sha, path):
    return fetch(f"https://raw.githubusercontent.com/{repo}/{sha}/{path}")


# ---------------------------------------------------------------- normalisation
class _NoDocstrings(ast.NodeTransformer):
    def generic_visit(self, node):
        body = getattr(node, "body", None)
        if isinstance(body, list):
            node.body = [s for s in body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
                                                 and isinstance(s.value.value, str))] or [ast.Pass()]
        return super().generic_visit(node)


def split_shell(source):
    """(shell and magic lines, remaining Python source)."""
    shell, py, cont = [], [], False
    for line in source.splitlines():
        if cont or line.lstrip().startswith(("!", "%")):
            part = line.strip().rstrip("\\").strip()
            if cont:
                shell[-1] += " " + part   # one command, however it is wrapped
            else:
                shell.append(part)
            cont = line.rstrip().endswith("\\")
        else:
            py.append(line)
    return shell, "\n".join(py)


def text_lines(source):
    out = []
    for line in source.splitlines():
        line = re.sub(r"(^|\s)#(?!!).*$", "", line).strip()
        if line:
            out.append(line)
    return out


def lines_of(source):
    """Comparable lines of one cell: shell lines plus re-formatted Python (text fallback if it does not parse)."""
    shell, py = split_shell(source)
    try:
        body = ast.unparse(_NoDocstrings().visit(ast.parse(py)))
        py_lines = [x.strip() for x in body.splitlines() if x.strip() and x.strip() != "pass"]
    except SyntaxError:
        py_lines = text_lines(py)
    return [x for x in text_lines("\n".join(shell)) + py_lines]


def key(line):
    line = re.sub(r"\s+", "", line)
    return re.sub(r"[\"']", "", line) if line.startswith(("!", "%")) else line.replace('"', "'")


def settings(source):
    """name -> set of literal values, from assignments, keyword arguments and --name=value flags."""
    found = {}
    shell, py = split_shell(source)
    for name, value in re.findall(r"--([\w-]+)[= ]([^\s\\-][^\s\\]*)", " ".join(shell)):
        found.setdefault(name, set()).add(value.strip("\"'"))
    try:
        tree = ast.parse(py)
    except SyntaxError:
        return found
    for node in ast.walk(tree):
        pairs = []
        if isinstance(node, ast.Assign):
            pairs = [(t.id, node.value) for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.keyword) and node.arg:
            pairs = [(node.arg, node.value)]
        elif isinstance(node, ast.Dict):
            pairs = [(k.value, v) for k, v in zip(node.keys, node.values)
                     if isinstance(k, ast.Constant) and isinstance(k.value, str)]
        for name, value in pairs:
            try:
                found.setdefault(name, set()).add(repr(ast.literal_eval(value)))
            except (ValueError, TypeError, SyntaxError):
                pass
    return found


# ---------------------------------------------------------------- course baseline
def code_cells(text):
    nb = nbformat.reads(text, as_version=4)
    code = [c.source for c in nb.cells if c.cell_type == "code"]
    shown = [b for c in nb.cells if c.cell_type == "markdown" for b in FENCE.findall(c.source)]
    return code, shown


def baseline(repo_sha, path, pages):
    """(list of course snippets, newest first; description of what was compared)."""
    snippets, notes = [], []
    if path:
        repo, sha = repo_sha
        history = api(repo, f"commits?path={path}&per_page=100" + (f"&sha={sha}" if sha else ""))
        sha = sha or history[0]["sha"]
        code, shown = code_cells(raw(repo, sha, path))
        snippets += code + shown
        older = 0
        for commit in history:
            try:
                c, s = code_cells(raw(repo, commit["sha"], path))
            except Exception as error:   # a few old revisions are not valid notebooks
                print(f"  skipped revision {commit['sha'][:7]} of {path}: {type(error).__name__}")
                continue
            snippets += c + s
            older += 1
        notes.append(f"[`{repo}` `{path}`](https://github.com/{repo}/blob/{sha}/{path}) at `{sha[:7]}`, "
                     f"{len(code)} code cells, plus {older} revisions from its history and code shown in its text")
    if pages:
        repo, sha = COURSE
        tree = api(repo, f"git/trees/{sha}?recursive=1")["tree"]
        names = [t["path"] for t in tree if re.match(rf"units/en/{pages}/.*\.mdx$", t["path"])]
        for name in names:
            snippets += FENCE.findall(raw(repo, sha, name))
        notes.append(f"code blocks on {len(names)} course pages in [`units/en/{pages}`]"
                     f"(https://github.com/{repo}/tree/{sha}/units/en/{pages}) at `{sha[:7]}`")
    return snippets, notes


# ---------------------------------------------------------------- comparison
def compare(my_source_cells, snippets):
    course = [(s, {key(x) for x in lines_of(s)}) for s in snippets]
    everything = set().union(*(k for _, k in course), *({key(x) for x in text_lines(s)} for s in snippets))
    results = []
    for index, source in my_source_cells:
        lines = lines_of(source)
        if not lines:
            continue
        keys = {key(x) for x in lines}
        new = [x for x in lines if key(x) not in everything]
        # closest course cell; max() keeps the first, i.e. the newest, on ties
        best, shared = max(((s, 2 * len(keys & k) / (len(keys) + len(k))) for s, k in course if k),
                           key=lambda pair: pair[1], default=("", 0))
        differing = []
        if shared >= 0.5:
            mine, theirs = settings(source), settings(best)
            differing = [(n, sorted(theirs[n]), sorted(mine[n])) for n in sorted(mine.keys() & theirs.keys())
                         if not mine[n] <= theirs[n]]
        if not new and not differing:
            kind = "same"
        elif new and all(SETUP.search(x) for x in new) and not differing:
            kind = "setup"
        elif shared < 0.3 and len(new) >= 0.7 * len(lines):
            kind = "added"
        else:
            kind = "changed"
        results.append(dict(cell=index, kind=kind, lines=len(lines), new=new, differing=differing))
    return results


def excerpt(lines):
    safe = [x for x in lines if not SETUP.search(x) and not PRIVATE.search(x)]
    shown = [x[:110] for x in safe[:MAX_LINES]]
    if len(lines) > len(shown):
        shown.append(f"... {len(lines) - len(shown)} more line(s) not shown")
    return shown


def report(folder):
    out = [f"# Notebook diff: {folder}", "",
           "Generated by [`scripts/course_diff.py`](../../../scripts/course_diff.py). Code cells only; outputs, metadata,",
           "comments, docstrings and formatting are ignored. \"Not in the course\" means a line was found in none of the sources",
           "listed below; such a line may still come from library documentation. Excerpts only.", ""]
    for name, repo_sha, path, pages in UNITS[folder]:
        out += [f"## `{name}`", ""]
        if not path:
            out += ["No official course notebook to compare against."
                    + (" The course gives this unit as web pages and shell commands, so no changes are claimed." if pages
                       else " This notebook is new work."), ""]
            continue
        snippets, notes = baseline(repo_sha, path, pages)
        nb = nbformat.read(ROOT / "units" / folder / name, as_version=4)
        results = compare([(i, c.source) for i, c in enumerate(nb.cells) if c.cell_type == "code"], snippets)
        total = sum(r["lines"] for r in results)
        new = sum(len(r["new"]) for r in results)
        count = {k: sum(r["kind"] == k for r in results) for k in ("same", "setup", "changed", "added")}
        out += ["Compared with:"] + [f"* {n}" for n in notes] + ["",
                "| code cells | match the course | Colab setup only | changed | added |", "|---|---|---|---|---|",
                f"| {len(results)} | {count['same']} | {count['setup']} | {count['changed']} | {count['added']} |", "",
                f"{total - new} of {total} compared lines appear in the course sources.", ""]
        for r in results:
            if r["kind"] not in ("changed", "added"):
                continue
            out += [f"### Cell {r['cell']}: {r['kind']} ({len(r['new'])} of {r['lines']} lines not in the course)", ""]
            for n, theirs, mine in r["differing"]:
                text = f"`{n}`: closest course cell {', '.join(theirs)}; mine {', '.join(mine)}"
                if not PRIVATE.search(text) and len(text) < 200:
                    out.append(f"* setting {text}")
            if r["differing"]:
                out.append("")
            if r["new"]:
                out += ["```text"] + excerpt(r["new"]) + ["```", ""]
        print(f"{folder}/{name}: {count}, {total - new}/{total} lines in course")
    target = ROOT / "units" / folder / "results" / "course_diff.md"
    target.parent.mkdir(exist_ok=True)
    target.write_text("\n".join(out).rstrip() + "\n")


if __name__ == "__main__":
    for unit in sys.argv[1:] or UNITS:
        report(unit)
