"""Nothing private in the repository. The maintainer keeps a list of private terms (names of
people, assistants, customers and hosts) outside it, in a file named by
``NEOCORE_PRIVATE_TERMS`` (one term a line, ``#`` for a comment); no tracked file may hold one,
written apart, joined or with ``_``/``-`` between its words. Added lines versus origin/main
are checked too, including uncommitted tracked edits. Without the list the test is skipped:
the list is private itself. History is left alone; the branch is squashed at merge."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _tracked() -> list[Path]:
    try:
        listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True,
                                check=True).stdout.decode("utf-8")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [ROOT / name for name in listed.split("\0") if name]


def _pattern(term: str) -> re.Pattern[str]:
    joined = r"[\s_-]*".join(re.escape(word) for word in term.split())
    return re.compile(rf"(?<![A-Za-z0-9]){joined}(?![A-Za-z0-9])", re.I)


def _added_lines() -> list[tuple[str, int, str]]:
    diff = subprocess.run(
        ["git", "diff", "--no-ext-diff", "--no-textconv", "--unified=0", "origin/main", "--"],
        cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8", "replace")
    name, number = "?", 0
    added = []
    for line in diff.splitlines():
        if line.startswith("+++ b/"):
            name = line[6:]
        elif line.startswith("@@"):
            number = int(re.search(r"\+(\d+)", line).group(1))
        elif line.startswith("+"):
            added.append((name, number, line[1:]))
            number += 1
    return added


def test_no_private_term_is_in_a_tracked_file() -> None:
    listed = os.environ.get("NEOCORE_PRIVATE_TERMS", "")
    if not listed:
        pytest.skip("NEOCORE_PRIVATE_TERMS names no list")
    terms = [line.strip() for line in Path(listed).read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.strip().startswith("#")]
    patterns = [_pattern(term) for term in terms]
    found: list[str] = []
    for path in _tracked():
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue  # binary files and files deleted in the working tree
        for number, line in enumerate(text.splitlines(), 1):
            if any(pattern.search(line) for pattern in patterns):
                # The place only: printing the line would print the private term.
                found.append(f"{path.relative_to(ROOT).as_posix()}:{number}")
    for name, number, line in _added_lines():
        if any(pattern.search(line) for pattern in patterns):
            found.append(f"added:{name}:{number}")
    assert found == [], f"private terms at {', '.join(found[:20])}"


def test_privacy_guard_checks_branch_added_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "test@example.invalid")
    git("config", "user.name", "Test")
    (tmp_path / "notes.txt").write_text("public\n", encoding="utf-8")
    git("add", "notes.txt")
    git("commit", "-qm", "base")
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    # Exercise the branch gate independently of the current-file scanner.
    (tmp_path / "notes.txt").write_text("public\nCedar_Cove\n", encoding="utf-8")
    listed = tmp_path / "terms.txt"
    listed.write_text("Cedar Cove\n", encoding="utf-8")
    monkeypatch.setenv("NEOCORE_PRIVATE_TERMS", str(listed))
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    monkeypatch.setitem(globals(), "_tracked", lambda: [])  # isolate the added-line gate
    with pytest.raises(AssertionError, match="added:notes.txt"):
        test_no_private_term_is_in_a_tracked_file()
