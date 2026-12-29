"""NeoSift: the local relevance filter is used when installed, fails open, and installs safely."""

import hashlib
import io
import json
import signal
import subprocess
import sys
import urllib.error
import zipfile
from pathlib import Path
from typing import Any

import pytest

from neocore.assistant import neosift
from neocore.assistant.filter import Gate, notice
from neocore.assistant.memory import DevMemory, Turn
from tests.test_assistant import _claude, _jsonl


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(neosift, "_STATE", {"down": 0.0, "starts": 0, "next": 0.0})


def test_server_tokens_match_pair_encoding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from safetensors.torch import save_file

    from neocore import neosift_server as server

    # Exercise the standalone scorer without downloading a tokenizer or model.
    vocab = {word: i for i, word in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "a", "b"])}
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    backend.post_processor = tokenizers.processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]",
        cls_token="[CLS]", sep_token="[SEP]",
    )
    tokenizer.save_pretrained(tmp_path)
    config = transformers.BertConfig(vocab_size=len(vocab), hidden_size=8, num_hidden_layers=1,
                                     num_attention_heads=2, intermediate_size=12)
    config.save_pretrained(tmp_path)
    save_file(server.NeoSift(config).state_dict(), str(tmp_path / "model.safetensors"))
    # The three template tokens leave an odd budget. With two long inputs, the original
    # lengths determine which side keeps the last token.
    (tmp_path / "neosift.json").write_text('{"name": "test", "max_length": 20}')
    monkeypatch.setattr(server, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(server, "device", lambda: "cpu")
    scorer = server.Scorer()
    observed = []

    def capture(_model, args, kwargs):
        observed.append(args if args else (kwargs["input_ids"], kwargs["attention_mask"]))

    scorer.model.register_forward_pre_hook(capture, with_kwargs=True)

    texts = ["", "a [PAD] b", "b " * 20, "a " * 605] * 16 + ["b", "a b", "b"]
    kinds = ["fact" if i % 2 else "excerpt" for i in range(len(texts))]
    for prompt in ("", "a b", "a " * 40):
        observed.clear()
        assert len(scorer(prompt, [], texts, kinds)) == len(texts)
        assert len(observed) == 2
        for start, (ids, mask) in zip((0, 64), observed):
            batch = [f"({kind}) {text[:900]}" for kind, text in
                     zip(kinds[start:start + 64], texts[start:start + 64])]
            expected = tokenizer([prompt] * len(batch), batch, truncation="longest_first",
                                 max_length=20, padding=True, return_tensors="pt")
            assert torch.equal(ids, expected["input_ids"])
            assert torch.equal(mask, expected["attention_mask"])


def _memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DevMemory:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    _jsonl(tmp_path / ".claude/projects/p/a.jsonl",
           _claude("s1", "u1", "The Acme CRM Xero sync runs nightly at 2am.", "Ok.")
           + _claude("s2", "u2", "The Orbit ledger screen runs a sync animation.", "Ok."))
    (tmp_path / "dev").mkdir()
    config = {"relevance": "filter", "relevance_scorer": "neosift", "facts_enabled": False,
              **neosift.POLICY}
    (tmp_path / "dev/config.json").write_text(json.dumps(config))
    memory = DevMemory(tmp_path / "dev")
    memory.ingest()
    memory.maintain()
    memory.gate.second = False
    return memory


def test_neosift_scores_with_kinds_and_the_whole_reply_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    memory = _memory(tmp_path, monkeypatch)
    seen: dict[str, Any] = {}

    def fake(prompt: str, context: list[dict[str, str]], texts: list[str], kinds: list[str],
             **_: Any) -> list[float]:
        seen.update(context=context, kinds=kinds)
        return [0.9 if "Acme CRM" in t else 0.1 for t in texts]

    monkeypatch.setattr(neosift, "scores", fake)
    reply = "Looked at the sync. " + "detail " * 300 + "Shall I move it to 3am?"
    last = Turn("claude-code", "s9", "u9", "p", "2026-10-20", "check the sync", reply)
    text = memory.recall("when does the Xero sync run?", exclude_session="s9",
                         host="claude-code", since="9999", last=last)
    assert "nightly at 2am" in text and "animation" not in text
    assert seen["context"][-1]["text"].endswith("Shall I move it to 3am?")  # NeoSift reads the end
    assert set(seen["kinds"]) <= {"fact", "excerpt"} and seen["kinds"]


def test_neosift_down_gives_unfiltered_recall_and_starts_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    memory = _memory(tmp_path, monkeypatch)
    started: list[Path] = []

    def refused(*_: Any, **__: Any) -> list[float]:
        raise urllib.error.URLError(ConnectionRefusedError())

    monkeypatch.setattr(neosift, "scores", refused)
    monkeypatch.setattr(neosift, "ensure", lambda home: started.append(home))
    text = memory.recall("when does the Xero sync run?")
    assert "nightly at 2am" in text  # fails open: memory still arrives, unfiltered
    assert started == [tmp_path / "dev"]
    record = json.loads((tmp_path / "dev/recall_log.jsonl").read_text().splitlines()[-1])
    assert record["status"].startswith("error:URLError")


def test_a_failed_connect_skips_neosift_for_a_while(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def refused(request: Any, timeout: float) -> Any:
        calls.append(request.full_url)
        raise urllib.error.URLError(ConnectionRefusedError())

    monkeypatch.setattr(neosift.urllib.request, "urlopen", refused)
    with pytest.raises(urllib.error.URLError):
        neosift.scores("p", [], ["t"], ["excerpt"])
    with pytest.raises(neosift.Skipped):  # within SKIP_FOR: no second ~2 s connect
        neosift.scores("p", [], ["t"], ["excerpt"])
    assert len(calls) == 1

    neosift._STATE.update(down=0.0, starts=2, next=9e12)  # the skip is over; it answers again
    monkeypatch.setattr(neosift.urllib.request, "urlopen",
                        lambda request, timeout: _Response(b'{"scores": [0.7]}'))
    assert neosift.scores("p", [], ["t"], ["excerpt"]) == [0.7]
    assert neosift._STATE == {"down": 0.0, "starts": 0, "next": 0.0}  # start backoff reset


def test_only_a_server_that_is_down_gets_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = Gate(tmp_path, {"relevance": "filter", "relevance_scorer": "neosift"})
    started: list[Path] = []
    monkeypatch.setattr(neosift, "ensure", lambda home: started.append(home))
    loading = urllib.error.HTTPError("u", 503, "loading", None, None)  # type: ignore[arg-type]
    for error in (loading, neosift.Skipped("skipped")):
        def fail(*_: Any, error: Exception = error, **__: Any) -> list[float]:
            raise error

        monkeypatch.setattr(neosift, "scores", fail)
        with pytest.raises(OSError):
            gate._score("p", [], ["t"])
    assert started == []  # running but failing, or skipped: nothing to start

    def refused(*_: Any, **__: Any) -> list[float]:
        raise urllib.error.URLError(ConnectionRefusedError())

    monkeypatch.setattr(neosift, "scores", refused)
    with pytest.raises(urllib.error.URLError):
        gate._score("p", [], ["t"])
    assert started == [tmp_path]


def test_ensure_checks_health_and_backs_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "sift").mkdir()
    spawned: list[list[str]] = []
    monkeypatch.setattr(neosift, "installed", lambda home: True)
    monkeypatch.setattr(neosift.subprocess, "Popen",
                        lambda command, **_: spawned.append(command))
    answer: list[Any] = [{"ok": False, "loading": True, "pid": 7}]
    monkeypatch.setattr(neosift, "health", lambda port=neosift.PORT: answer[0])
    neosift.ensure(tmp_path)
    assert spawned == []  # it answers (still loading): no second server

    answer[0] = None
    neosift.ensure(tmp_path)
    neosift.ensure(tmp_path)  # again at once: waits a minute first
    assert len(spawned) == 1 and spawned[0][-3:] == ["serve", "--port", str(neosift.PORT)]
    waits = []
    for _ in range(3):
        waits.append(neosift._STATE["next"] - neosift.time.time())
        neosift._STATE["next"] = 0.0  # the wait is over and it still does not answer
        neosift.ensure(tmp_path)
    waits.append(neosift._STATE["next"] - neosift.time.time())
    assert [round(w, -1) for w in waits] == [60, 300, 1800, 1800] and len(spawned) == 4


def test_notice_says_neosift_recall_goes_in_unfiltered(tmp_path: Path) -> None:
    gate = Gate(tmp_path, {"relevance": "filter", "relevance_scorer": "neosift"})
    for error in ("URLError", "Skipped", "Skipped", "URLError", "URLError"):
        gate._track(error)
    assert json.loads((tmp_path / "health.json").read_text())["failures"] == 3  # skips: not
    text = notice(tmp_path, now=1000)
    assert "NeoSift" in text and "unfiltered" in text and "neocore sift status" in text
    assert "no memory is being injected" not in text


def _archive(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


class _Response(io.BytesIO):
    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _fake_install(monkeypatch: pytest.MonkeyPatch, seconds: float, device: str = "cuda"
                  ) -> list[list[str]]:
    commands: list[list[str]] = []
    monkeypatch.setattr(neosift, "gpu", lambda: device)
    monkeypatch.setattr(neosift, "_run", lambda command: commands.append(command))
    monkeypatch.setattr(neosift, "_python", lambda venv: venv / "python")

    def run(command: list[str], **_: Any) -> subprocess.CompletedProcess:
        commands.append(command)
        out = json.dumps({"device": device, "seconds": seconds, "model": neosift.NAME})
        return subprocess.CompletedProcess(command, 0, stdout=out + "\n")

    monkeypatch.setattr(neosift.subprocess, "run", run)
    return commands


def test_install_checks_the_hash_and_the_speed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _archive({"neosift.json": json.dumps({"name": neosift.NAME}).encode(),
                     "model.safetensors": b"weights"})
    monkeypatch.setattr(neosift, "MODEL_SHA256", hashlib.sha256(data).hexdigest())
    commands = _fake_install(monkeypatch, seconds=0.2)
    settings = neosift.install(tmp_path, opener=lambda url, timeout: _Response(data))
    assert settings["relevance_scorer"] == "neosift" and settings["relevance_threshold"] == 0.4
    sift = tmp_path / "sift"
    assert (sift / "model/model.safetensors").read_bytes() == b"weights"
    assert (sift / "server.py").read_text(encoding="utf-8").startswith('"""NeoSift local')
    # A CUDA torch on an NVIDIA machine; macOS has no CUDA wheels, so it keeps the default one.
    cuda_torch = any("download.pytorch.org" in " ".join(c) for c in commands)
    assert cuda_torch == (sys.platform != "darwin")
    (sift / "venv").mkdir()
    (sift / "venv/python").write_text("")
    assert json.loads((sift / "ready.json").read_text())["name"] == neosift.NAME
    assert neosift.installed(tmp_path)

    (sift / "model/neosift.json").unlink()  # forces a fresh download
    with pytest.raises(OSError, match="pinned hash"):
        neosift.install(tmp_path, opener=lambda url, timeout: _Response(data + b"tampered"))
    assert not (sift / f"{neosift.NAME}.zip.part").exists()
    assert (sift / "venv/python").exists()  # kept, so a retry is cheaper
    assert not neosift.installed(tmp_path)  # but an unfinished install is not "installed"


def test_install_refuses_slow_machines_and_machines_without_a_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _archive({"neosift.json": json.dumps({"name": neosift.NAME}).encode()})
    monkeypatch.setattr(neosift, "MODEL_SHA256", hashlib.sha256(data).hexdigest())
    _fake_install(monkeypatch, seconds=6.0)
    with pytest.raises(RuntimeError, match="needs under"):
        neosift.install(tmp_path, opener=lambda url, timeout: _Response(data))
    assert not (tmp_path / "sift").exists()  # 2-3 GB that can never be used here: removed

    _fake_install(monkeypatch, seconds=0.2)

    def crash(command: list[str], **_: Any) -> subprocess.CompletedProcess:
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(neosift.subprocess, "run", crash)
    with pytest.raises(subprocess.CalledProcessError):
        neosift.install(tmp_path, opener=lambda url, timeout: _Response(data))
    assert not (tmp_path / "sift").exists()
    _fake_install(monkeypatch, seconds=0.2, device="")
    with pytest.raises(RuntimeError, match="no graphics card"):
        neosift.install(tmp_path)


def test_archive_with_paths_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _archive({"../evil.py": b"x"})
    monkeypatch.setattr(neosift, "MODEL_SHA256", hashlib.sha256(data).hexdigest())
    _fake_install(monkeypatch, seconds=0.2)
    with pytest.raises(OSError, match="unexpected file names"):
        neosift.install(tmp_path, opener=lambda url, timeout: _Response(data))
    assert not (tmp_path / "evil.py").exists()


def test_neosift_calibration_is_used_by_stats(tmp_path: Path) -> None:
    from neocore.assistant.filter import stats

    (tmp_path / "recall_log.jsonl").write_text(json.dumps(
        {"at": "2999-01-01T00:00:00Z", "mode": "filter", "scores": [0.95], "kept": 1}) + "\n")
    jev = stats(tmp_path, config={})["est_relevant_share_of_injected"]
    sift = stats(tmp_path, config={"relevance_scorer": "neosift", **neosift.POLICY})
    assert sift["est_relevant_share_of_injected"] == neosift.CALIBRATION[9][0] != jev


def test_remove_stops_the_recorded_server_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(neosift.os, "kill", lambda pid, sig: killed.append((pid, sig)))
    answers: list[Any] = [{"ok": True, "pid": 4242}, None]
    monkeypatch.setattr(neosift, "health", lambda port=neosift.PORT: answers.pop(0))
    (tmp_path / "sift").mkdir()
    (tmp_path / "sift/server.pid").write_text("4242")
    neosift.remove(tmp_path)
    assert killed == [(4242, signal.SIGTERM)] and not (tmp_path / "sift").exists()

    # A pid file the running server does not match (stale after a reboot): nothing is killed.
    answers[:] = [None]
    (tmp_path / "sift").mkdir()
    (tmp_path / "sift/server.pid").write_text("4243")
    neosift.remove(tmp_path)
    assert killed == [(4242, signal.SIGTERM)] and not (tmp_path / "sift").exists()


def test_scores_go_on_the_shared_scale() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from neocore.neosift_server import rescale

    scale = [[0, 0], [0.35, 0.40], [0.40, 0.50], [0.50, 0.60], [1, 1]]
    assert [round(rescale(s, scale), 6) for s in (0.0, 0.35, 0.375, 0.5, 1.0)] == [
        0.0, 0.4, 0.45, 0.6, 1.0]
    assert rescale(0.123, [[0.0, 0.0], [1.0, 1.0]]) == pytest.approx(0.123)


def _older(home: Path, seconds: float = 0.1) -> Path:
    """A NeoSift installed by an earlier release."""
    sift = home / "sift"
    (sift / "model").mkdir(parents=True)
    (sift / "model/neosift.json").write_text(json.dumps({"name": "neosift-32m-r10"}))
    (sift / "model/model.safetensors").write_bytes(b"old")
    (sift / "server.py").write_text("old server")
    (sift / "ready.json").write_text(json.dumps({"name": "neosift-32m-r10", "seconds": seconds}))
    (sift / "venv").mkdir()
    (sift / "venv/python").write_text("")
    return sift


def _new_model(monkeypatch: pytest.MonkeyPatch) -> bytes:
    data = _archive({"neosift.json": json.dumps({"name": neosift.NAME}).encode(),
                     "model.safetensors": b"new"})
    monkeypatch.setattr(neosift, "MODEL_SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(neosift, "ensure", lambda home: None)
    monkeypatch.setattr(neosift, "health", lambda port=neosift.PORT: None)
    return data


def test_an_installed_neosift_moves_to_the_new_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _new_model(monkeypatch)
    _fake_install(monkeypatch, seconds=0.2)
    sift = _older(tmp_path)
    kept: list[int] = []
    result = neosift.upgrade(tmp_path, opener=lambda url, timeout: _Response(data),
                             keep=lambda: kept.append(1))
    assert result == {"from": "neosift-32m-r10", "to": neosift.NAME} and kept
    assert (sift / "model/model.safetensors").read_bytes() == b"new"
    assert (sift / "server.py").read_text(encoding="utf-8").startswith('"""NeoSift local')
    assert neosift.installed(tmp_path) and neosift.model_name(tmp_path) == neosift.NAME
    assert not any((sift / name).exists() for name in ("next", "previous", "upgrade.json"))

    def never(*_: Any, **__: Any) -> Any:
        raise AssertionError("already on this model")

    assert neosift.upgrade(tmp_path, opener=never) == {}


def test_a_failed_upgrade_keeps_the_model_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _new_model(monkeypatch)
    sift = _older(tmp_path)
    calls: list[str] = []

    def bad(url: str, timeout: float) -> _Response:
        calls.append(url)
        return _Response(data + b"tampered")

    def check(result: dict[str, Any], why: str) -> None:
        assert result["kept"] == "neosift-32m-r10" and why in result["error"]
        assert (sift / "model/model.safetensors").read_bytes() == b"old"
        assert (sift / "server.py").read_text() == "old server" and neosift.installed(tmp_path)
        assert not (sift / "next").exists()

    _fake_install(monkeypatch, seconds=0.2)
    check(neosift.upgrade(tmp_path, opener=bad), "pinned hash")
    assert neosift.upgrade(tmp_path, opener=bad) == {} and len(calls) == 1  # not again today
    (sift / "upgrade.json").unlink()
    _fake_install(monkeypatch, seconds=6.0)
    check(neosift.upgrade(tmp_path, opener=lambda url, timeout: _Response(data)), "takes 6.0 s")

    # Forced onto a slow machine before: that speed was accepted, so it still gets the new model.
    (sift / "upgrade.json").unlink()
    (sift / "ready.json").write_text(json.dumps({"seconds": 6.0}))
    assert neosift.upgrade(
        tmp_path, opener=lambda url, timeout: _Response(data))["to"] == neosift.NAME


def test_an_interrupted_upgrade_puts_the_model_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _new_model(monkeypatch)
    _fake_install(monkeypatch, seconds=0.2)
    sift = _older(tmp_path)
    (sift / "upgrade.json").write_text(json.dumps(
        {"name": neosift.NAME, "at": neosift.time.time()}))
    (sift / "model").rename(sift / "previous")
    assert neosift.upgrade(tmp_path) == {}  # tried today already
    assert neosift.installed(tmp_path) and neosift.model_name(tmp_path) == "neosift-32m-r10"


def test_the_sync_upgrades_neosift_unless_updates_are_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from neocore.assistant import memory

    _older(tmp_path)
    monkeypatch.delenv("NEOCORE_NO_UPDATE", raising=False)
    monkeypatch.setattr(neosift, "upgrade", lambda home, keep=None: {"to": neosift.NAME})
    run = memory._maybe_upgrade_sift
    assert run(tmp_path, lambda: None) == {}  # NeoSift is not what filters here
    (tmp_path / "config.json").write_text(json.dumps({"relevance_scorer": "neosift"}))
    assert run(tmp_path, lambda: None) == {"neosift": {"to": neosift.NAME}}
    monkeypatch.setenv("NEOCORE_NO_UPDATE", "1")
    assert run(tmp_path, lambda: None) == {}
