"""Before a GitHub release goes to PyPI: its tag, its kind and the package's version agree.

Every NeoCore install moves to a new stable release (``0.4.0``) within a day, on its own
(``neocore.update``). Pre-releases (``0.4.0rc1``) reach only people who ask for them
(``pip install --pre``). So a GitHub pre-release must carry a pre-release version, which is how
a release is held back for testing, and a full release a plain stable one. A mismatch stops the
publish before anything is uploaded.

    TAG=v0.4.0 PRERELEASE=false python scripts/release/check_channel.py

A manual run of the publish workflow (``workflow_dispatch``) has no GitHub release to read: it
must run on the release's tag, and the version itself says whether it is a pre-release.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STABLE = re.compile(r"\d+(\.\d+)*")  # what the updater offers (neocore.update.parse)
PRE = re.compile(r"\d+(\.\d+)*((a|b|rc)\d+(\.dev\d+)?|\.dev\d+)")


def project_version(root: Path = ROOT) -> str:
    """``[project] version`` in pyproject.toml ("" when there is none)."""
    try:
        text = (root / "pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        return ""
    section = re.search(r"^\[project\][ \t]*$(.*?)(?=^\[|\Z)", text, re.M | re.S)
    found = re.search(r'^version\s*=\s*"([^"]+)"', section.group(1) if section else "", re.M)
    return found.group(1) if found else ""


def code_version(root: Path = ROOT) -> str:
    """``__version__`` in the package: the version a new install reports and is checked by."""
    try:
        text = (root / "src" / "neocore" / "__init__.py").read_text(encoding="utf-8")
    except OSError:
        return ""
    found = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.M)
    return found.group(1) if found else ""


def problems(tag: str, prerelease: bool, version: str, code: str) -> list[str]:
    if not version:
        return ["pyproject.toml has no [project] version"]
    found = []
    if code != version:
        found.append(f"src/neocore/__init__.py says {code or 'no version'} but pyproject.toml "
                     f"says {version}: every install would fail its check after updating")
    if (tag[1:] if tag.startswith(("v", "V")) else tag) != version:
        found.append(f"the tag {tag or '(none)'} does not match the package version {version}")
    if prerelease and not PRE.fullmatch(version):
        found.append(f"a GitHub pre-release must carry a pre-release version (such as "
                     f"{version}rc1), not {version}: as it is, every install would take it")
    if not prerelease and not STABLE.fullmatch(version):
        found.append(f"a full release must carry a stable version (such as 0.4.0), not "
                     f"{version}: publish it as a pre-release, or give it a stable version")
    return found


def main() -> int:
    version = project_version()
    if os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch":
        if os.environ.get("GITHUB_REF_TYPE") != "tag":
            print("check_channel: a manual publish must run on the release's tag (\"Use "
                  "workflow from\" > Tags), not on a branch", file=sys.stderr)
            return 1
        tag = os.environ.get("GITHUB_REF_NAME", "").strip()
        flag = "false" if STABLE.fullmatch(version) else "true"
    else:
        tag = os.environ.get("TAG", "").strip()
        flag = os.environ.get("PRERELEASE", "").strip().lower()
        if flag not in ("true", "false"):
            print("check_channel: PRERELEASE must be true or false", file=sys.stderr)
            return 2
    found = problems(tag, flag == "true", version, code_version())
    for problem in found:
        print(f"check_channel: {problem}", file=sys.stderr)
    if not found:
        print(f"{version}: {'pre-release' if flag == 'true' else 'stable release'}, tag matches")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
