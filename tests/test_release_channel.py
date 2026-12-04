"""A GitHub release goes to PyPI only when its tag, its kind and the package's version agree:
every install takes a stable release within a day, so holding one back means a pre-release."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from neocore import __version__

_spec = importlib.util.spec_from_file_location(
    "check_channel", Path(__file__).resolve().parents[1] / "scripts" / "release" / "check_channel.py")
assert _spec is not None and _spec.loader is not None
channel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(channel)


def test_the_repository_versions_agree() -> None:
    assert channel.project_version() == channel.code_version() == __version__


@pytest.mark.parametrize(("tag", "prerelease", "version", "ok"), [
    ("v0.3.16", False, "0.3.16", True),
    ("0.3.16", False, "0.3.16", True),
    ("v0.3.16rc1", True, "0.3.16rc1", True),
    ("v0.3.16b2", True, "0.3.16b2", True),
    ("v0.3.16.dev3", True, "0.3.16.dev3", True),
    ("v0.3.16", False, "0.3.15", False),  # the tag and the package disagree
    ("v0.3.16", True, "0.3.16", False),  # held back on GitHub, yet every install would take it
    ("v0.3.16rc1", False, "0.3.16rc1", False),  # a full release no install would take
    ("v0.3.16.post1", False, "0.3.16.post1", False),
    ("", False, "0.3.16", False),
])
def test_tag_kind_and_version(tag: str, prerelease: bool, version: str, ok: bool) -> None:
    assert (channel.problems(tag, prerelease, version, version) == []) is ok


def test_the_code_must_report_the_released_version() -> None:
    found = channel.problems("v0.3.16", False, "0.3.16", "0.3.15")
    assert len(found) == 1 and "__init__.py" in found[0]


def test_the_script(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    for name in ("GITHUB_EVENT_NAME", "GITHUB_REF_TYPE", "GITHUB_REF_NAME"):
        monkeypatch.delenv(name, raising=False)  # GitHub Actions sets them for every run
    monkeypatch.setenv("TAG", f"v{__version__}")
    monkeypatch.setenv("PRERELEASE", "false")
    assert channel.main() == 0
    monkeypatch.setenv("PRERELEASE", "true")
    assert channel.main() == 1 and "pre-release version" in capsys.readouterr().err
    monkeypatch.setenv("PRERELEASE", "")
    assert channel.main() == 2


def test_a_manual_publish_must_run_on_the_release_tag(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    for name in ("TAG", "PRERELEASE"):
        monkeypatch.delenv(name, raising=False)  # a manual run has no GitHub release
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("GITHUB_REF_TYPE", "branch")
    monkeypatch.setenv("GITHUB_REF_NAME", "main")
    assert channel.main() == 1 and "tag" in capsys.readouterr().err
    monkeypatch.setenv("GITHUB_REF_TYPE", "tag")
    monkeypatch.setenv("GITHUB_REF_NAME", f"v{__version__}")
    assert channel.main() == 0
    monkeypatch.setenv("GITHUB_REF_NAME", "v9.9.9")
    assert channel.main() == 1


def test_publishing_runs_the_tests_and_the_channel_check_every_time() -> None:
    flows = Path(__file__).resolve().parents[1] / ".github" / "workflows"
    publish = (flows / "publish.yml").read_text(encoding="utf-8")
    assert "uses: ./.github/workflows/test.yml" in publish and "needs: test" in publish
    assert "workflow_call" in (flows / "test.yml").read_text(encoding="utf-8")
    step = publish.split("name: Check the release channel", 1)[1].split("- name:", 1)[0]
    assert "if:" not in step  # manual runs too


def test_versions_in_other_sections_are_not_read(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.other]\nversion = "9.9.9"\n\n[project]\nname = "x"\nversion = "0.3.16"\n',
        encoding="utf-8")
    assert channel.project_version(tmp_path) == "0.3.16"
    assert channel.project_version(tmp_path / "missing") == ""
