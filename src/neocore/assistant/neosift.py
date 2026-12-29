"""NeoSift: NeoCore's own relevance filter, run locally on a graphics card.

NeoSift 32M is a small cross-encoder trained to say which recalled memories would help with a
prompt. Frontier models graded the real coding-assistant prompts it learned from. On 337 later
prompts it had never seen, Version D (this release) puts 73.8% of the best five memories in its
own top five, against 69.4% for round 10, the model before it. It scores a 48-memory prompt in
under 0.1 s on a recent graphics card, but takes seconds on a desktop processor, longer than a
prompt can wait, so it is installed only where a graphics card is found (NVIDIA, or Apple
silicon). Without it, NeoCore injects its top matches within the budget.

``neocore sift install`` makes ``~/.neocore/sift``: its own Python environment (torch,
transformers), the pinned model and ``server.py`` (a copy of ``neocore.neosift_server``). After an
update, the background sync moves an installed NeoSift to the new release's model (``upgrade``).
The NeoCore daemon starts the server on the first prompt that needs it; it listens on 127.0.0.1 and
keeps nothing. When it cannot answer in time, the prompt gets unfiltered recall instead.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from neocore.llm import child_env

NAME = "neosift-32m-vd"
MODEL_URL = ("https://github.com/VincentPorquet777/neocore/releases/download/"
             f"{NAME}/{NAME}.zip")
# Pinned: a download that does not match is refused, never loaded.
MODEL_SHA256 = "eb30d4cf22319b8d0c4e6fab648b8984242126865e4538ec3c2f8f1dc7ad50a5"
PORT = 8796
TIMEOUT = 2.5  # seconds per scoring request; the hook waits 6 in all
MAX_SECONDS = 1.5  # slower than this per 48 memories on this machine: not installed
# Selection for NeoSift's scores. They are on one shared scale (``neosift.json`` "scale"), so
# these cut-offs and the ones users set keep their meaning when the model changes. On 337 later
# real prompts, Version D injects 8.5 memories per prompt with them, 68.5% graded useful
# (round 10: 8.9 and 63.1%), and delivers 25.2% of all useful candidates (24.3%).
POLICY = {"relevance_threshold": 0.4, "relevance_fallback": 0.35, "relevance_max_items": 12,
          "relevance_fallback_items": 2}
# Per 0.1 score bin on that scale: (share graded useful, share graded at least of some use), from
# Version D on the same 337 prompts (37,051 memories).
CALIBRATION = (
    (0.034, 0.099), (0.163, 0.382), (0.273, 0.559), (0.385, 0.692), (0.440, 0.744),
    (0.520, 0.771), (0.645, 0.859), (0.728, 0.921), (0.822, 0.956), (1.000, 1.000),
)
# NeoSift learned on English prompts. Measured with round 10 on the same 20 facts asked and stored in five
# languages, the right memory passes 0.4 for 18/20 in English but 8-9/20 in French, Spanish,
# Arabic and Chinese, so prompts in other languages get unfiltered recall instead.
# Words common in other languages and rare in English prompts. Left out because English or code
# uses them too: die, per, con, non, mit, den, del, em, su, pour, et, comment, ne, mi, dan, ada.
_ELSEWHERE = frozenset(
    # French
    "le la les des du est une pour dans que qui pas sur avec ce cette il elle nous vous je "
    "tu mes sont au aux quel quelle quels où oui comment pourquoi "
    # Spanish
    "el los las es y una por para qué cómo dónde está se lo usamos tenemos "
    # German
    "der das und ist nicht ein eine wie wo ich wir auf für dem nach auch noch oder wenn bitte "
    "warum haben wird "
    # Italian
    "di che è della gli sono questo questa perché anche cosa molto "
    # Portuguese
    "não uma são isso esta "
    # Dutch
    "het een niet ook maar zijn waarom hoe waar wij jij deze moet "
    # Swedish
    "och att det inte jag är som på vad hur varför ska "
    # Polish
    "nie jest się czy jak dlaczego gdzie tak ale który że "
    # Turkish
    "bir ve bu için ile nasıl neden değil yok "
    # Indonesian
    "yang tidak itu dengan untuk bagaimana kenapa saya kami bisa".split())
_ENGLISH = frozenset(
    "the an is are was were be of to in for with and or but not what which who where when "
    "why how do does did we you it this that i my our can should would there have has".split())


def english(text: str) -> bool:
    """Whether ``text`` reads as English (or as code), the language NeoSift was trained on:
    mostly ASCII letters, and no more function words of other languages than of English (far
    fewer, next to accented letters)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return True
    plain = sum(c.isascii() for c in letters)
    if plain < 0.85 * len(letters) or "¿" in text or "¡" in text:
        return False
    words = "".join(c.lower() if c.isalpha() else " " for c in text).split()
    other = sum(w in _ELSEWHERE for w in words)
    english_words = sum(w in _ENGLISH for w in words)
    if other and plain < len(letters) and other * 3 > english_words:
        return False
    return other <= english_words


# A refused connect to 127.0.0.1 takes ~2 s on Windows, so after one the next prompts skip
# NeoSift (unfiltered recall, no network call) for this long; a started server loads in ~10 s.
SKIP_FOR = 30.0
# Seconds before starting the server again while it keeps not answering: a machine where it can
# never start must not launch a torch process every minute. Reset by an answered prompt.
RESTART_AFTER = (60.0, 300.0, 1800.0)


RETRY_UPGRADE = 86400.0  # a model upgrade that failed is tried again a day later


class Skipped(OSError):
    """NeoSift did not answer moments ago, so this prompt does not wait for it again."""


def folder(home: Path) -> Path:
    return home / "sift"


def model_name(home: Path) -> str:
    """The name of the model in ``~/.neocore/sift``, or ``""``."""
    return str(_stamp(folder(home) / "model/neosift.json").get("name") or "")


def _stamp(path: Path) -> dict[str, Any]:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
        return found if isinstance(found, dict) else {}
    except (OSError, ValueError):
        return {}


def _python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def installed(home: Path) -> bool:
    """True only after an install passed its speed check (``ready.json``); a failed one can
    leave the environment and model behind."""
    sift = folder(home)
    return (sift / "ready.json").exists() and (sift / "server.py").exists() and \
        (sift / "model/neosift.json").exists() and _python(sift / "venv").exists()


def gpu() -> str:
    """``cuda`` with an NVIDIA driver, ``mps`` on Apple silicon, else ``""``."""
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return "mps"
    if shutil.which("nvidia-smi"):
        try:
            subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=20, check=True)
            return "cuda"
        except (OSError, subprocess.SubprocessError):
            return ""
    return ""


# -- scoring ---------------------------------------------------------------------------------


# The daemon is one long-lived process: when NeoSift last failed to connect, and the starts
# since it last answered (the next one not before ``next``).
_STATE: dict[str, float] = {"down": 0.0, "starts": 0, "next": 0.0}


def scores(prompt: str, context: list[dict[str, str]], texts: list[str], kinds: list[str], *,
           port: int = PORT, timeout: float = TIMEOUT) -> list[float]:
    """P(useful) per text from the local server. Raises OSError/ValueError on failure:
    ``Skipped`` (no network call) for ``SKIP_FOR`` seconds after a failed connect."""
    if time.time() - _STATE["down"] < SKIP_FOR:
        raise Skipped("NeoSift did not answer moments ago")
    body = json.dumps({"prompt": prompt, "context": context, "texts": texts,
                       "kinds": kinds}).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/score", data=body,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            answer = json.load(response)
    except urllib.error.HTTPError:
        raise  # it is running (loading, or failed this request): not down
    except (ConnectionError, urllib.error.URLError):
        _STATE["down"] = time.time()
        raise
    found = [float(s) for s in answer["scores"]]
    if len(found) != len(texts):
        raise ValueError("score count")
    _STATE.update(down=0.0, starts=0, next=0.0)
    return found


def health(port: int = PORT, timeout: float = 0.5) -> dict[str, Any] | None:
    """The server's /health answer; ``{}`` when something answers without one, ``None`` when
    nothing listens on the port."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health",  # noqa: S310
                                    timeout=timeout) as response:
            return dict(json.load(response))
    except urllib.error.HTTPError as error:  # 503 while the model loads
        try:
            return dict(json.load(error))
        except (OSError, ValueError, TypeError):
            return {}
    except urllib.error.URLError:
        return None
    except (OSError, ValueError, TypeError):
        return {}  # connected, but no usable answer: the port is taken all the same


def ensure(home: Path, port: int = PORT) -> None:
    """Start the local server when it is installed and nothing answers on its port, backing
    off while starts keep failing. The prompt that started it gets unfiltered recall; the model
    loads in ~10 s."""
    if time.time() < _STATE["next"] or not installed(home):
        return
    if health(port) is not None:
        return  # running (perhaps still loading): a second one would load the model for nothing
    starts = int(_STATE["starts"])
    _STATE.update(starts=starts + 1,
                  next=time.time() + RESTART_AFTER[min(starts, len(RESTART_AFTER) - 1)])
    sift = folder(home)
    flags: dict[str, Any] = {}
    if os.name == "nt":
        flags["creationflags"] = 0x08000000 | 0x00000200  # no window, own process group
    else:
        flags["start_new_session"] = True
    with (sift / "server.log").open("ab") as log:  # the server keeps its own copy
        subprocess.Popen([str(_python(sift / "venv")), str(sift / "server.py"), "serve",
                          "--port", str(port)], cwd=sift, stdin=subprocess.DEVNULL, stdout=log,
                         stderr=log, env=child_env(), **flags)


# -- install ---------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _run(command: list[str]) -> None:
    print("  $ " + " ".join(command), flush=True)
    subprocess.run(command, check=True, env=child_env())


# Bounded so a future major release cannot change what NeoSift runs on (the CUDA wheels make an
# exact torch pin fragile across graphics cards).
TORCH, TRANSFORMERS, SAFETENSORS = "torch>=2.4,<3", "transformers>=4.48,<5", "safetensors>=0.4,<1"


def torch_install(device: str) -> list[str]:
    """pip arguments for a torch that can use ``device``."""
    if device == "cuda" and sys.platform != "darwin":
        return [TORCH, "--index-url", "https://download.pytorch.org/whl/cu128"]
    return [TORCH]


def plan(device: str) -> list[str]:
    return [f"graphics card: {device or 'none found'}",
            "a separate Python environment with torch and transformers (~2-3 GB)",
            f"the {NAME} model (~120 MB, pinned hash) from GitHub",
            f"a speed check: NeoSift is switched on only if it scores a prompt in under "
            f"{MAX_SECONDS} s"]


def _fetch(work: Path, model: Path, opener: Any = None,
           keep: Callable[[], None] | None = None) -> None:
    """Download the pinned model through ``work`` into ``model``, replacing what is there only
    once the download matched its hash."""
    partial = work / f"{NAME}.zip.part"
    with (opener or urllib.request.urlopen)(MODEL_URL, timeout=600) as response, \
            partial.open("wb") as out:
        while block := response.read(1 << 20):
            out.write(block)
            if keep:
                keep()
    if _sha256(partial) != MODEL_SHA256:
        partial.unlink()
        raise OSError(f"{NAME} does not match its pinned hash; not used")
    if model.exists():
        shutil.rmtree(model)
    with zipfile.ZipFile(partial) as archive:
        names = archive.namelist()
        if any("/" in n or "\\" in n or n.startswith(".") for n in names):
            raise OSError("unexpected file names in the model archive")
        archive.extractall(model)
    partial.unlink()


def _bench(sift: Path, server: Path) -> dict[str, Any]:
    """Time the model beside ``server`` in NeoSift's environment."""
    out = subprocess.run([str(_python(sift / "venv")), str(server), "bench"], capture_output=True,
                         text=True, check=True, cwd=server.parent, env=child_env())
    bench = json.loads(out.stdout.strip().splitlines()[-1])
    return {"name": NAME, "device": bench["device"], "seconds": float(bench["seconds"])}


def upgrade(home: Path, *, opener: Any = None, keep: Callable[[], None] | None = None
            ) -> dict[str, Any]:
    """Move an installed NeoSift to this release's model (the background sync calls it). The new
    model is downloaded and timed beside the one in use, which stays if anything fails; the next
    try is a day later. No setting changes: scores stay on the scale the cut-offs were set on."""
    sift = folder(home)
    model, previous, staged = sift / "model", sift / "previous", sift / "next"
    if not model.exists() and previous.exists():
        previous.rename(model)  # interrupted between the two renames below
    if not installed(home) or model_name(home) == NAME:
        return {}
    note = sift / "upgrade.json"
    last = _stamp(note)
    if last.get("name") == NAME and 0 <= time.time() - float(last.get("at") or 0) < RETRY_UPGRADE:
        return {}
    note.write_text(json.dumps({"name": NAME, "at": time.time()}), encoding="utf-8")
    before = model_name(home)
    source = Path(__file__).resolve().parent.parent / "neosift_server.py"
    # Someone who forced NeoSift onto a slower machine keeps the speed they accepted.
    limit = max(MAX_SECONDS, 1.25 * float(_stamp(sift / "ready.json").get("seconds") or 0))
    try:
        shutil.rmtree(staged, ignore_errors=True)
        staged.mkdir()
        _fetch(staged, staged / "model", opener, keep)
        shutil.copy2(source, staged / "server.py")
        ready = _bench(sift, staged / "server.py")
        if ready["seconds"] > limit:
            raise RuntimeError(f"{NAME} takes {ready['seconds']:.1f} s per prompt here")
        stop(home)
        # The server first: it also runs the older model, but an older server would not put the
        # new model's scores on the shared scale.
        shutil.copy2(source, sift / "server.py")
        shutil.rmtree(previous, ignore_errors=True)
        model.rename(previous)
        try:
            (staged / "model").rename(model)
        except OSError:
            previous.rename(model)
            raise
        (sift / "ready.json").write_text(json.dumps(ready), encoding="utf-8")
        note.unlink(missing_ok=True)
        stop(home)  # a prompt may have started it on the older model meanwhile
        shutil.rmtree(previous, ignore_errors=True)
        result = {"from": before, "to": NAME}
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError,
            zipfile.BadZipFile, subprocess.SubprocessError) as error:
        result = {"kept": before, "error": f"{type(error).__name__}: {error}"[:300]}
    shutil.rmtree(staged, ignore_errors=True)
    ensure(home)
    return result


def install(home: Path, *, force: bool = False, opener: Any = None) -> dict[str, Any]:
    """Make ``~/.neocore/sift`` and return the config settings that switch NeoSift on.
    Raises RuntimeError when this machine is too slow for it (unless ``force``)."""
    device = gpu()
    if not device and not force:
        raise RuntimeError("no graphics card found; NeoSift would be too slow here")
    sift = folder(home)
    sift.mkdir(parents=True, exist_ok=True)
    (sift / "ready.json").unlink(missing_ok=True)  # installed again only once this one passes
    venv = sift / "venv"
    if not _python(venv).exists():
        _run([sys.executable, "-m", "venv", str(venv)])
    python = str(_python(venv))
    _run([python, "-m", "pip", "install", "--upgrade", "pip"])
    _run([python, "-m", "pip", "install", *torch_install(device)])
    _run([python, "-m", "pip", "install", TRANSFORMERS, SAFETENSORS])
    model = sift / "model"
    if model_name(home) != NAME:
        stop(home)  # it holds the model it is running
        print(f"  downloading {NAME} ...", flush=True)
        _fetch(sift, model, opener)
    shutil.copy2(Path(__file__).resolve().parent.parent / "neosift_server.py", sift / "server.py")
    # A failed download or pip step keeps the folder, so trying again is cheaper; a speed check
    # that crashes or refuses means NeoSift cannot run here, so its 2-3 GB go.
    try:
        ready = _bench(sift, sift / "server.py")
        seconds = ready["seconds"]
        print(f"  NeoSift on {ready['device']}: {seconds:.2f} s per 48-memory prompt")
        if seconds > MAX_SECONDS and not force:
            raise RuntimeError(f"NeoSift takes {seconds:.1f} s per prompt here; it needs under "
                               f"{MAX_SECONDS} s (removed {sift})")
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError,
            subprocess.SubprocessError):
        remove(home)
        raise
    (sift / "ready.json").write_text(json.dumps(ready), encoding="utf-8")
    return {"relevance": "filter", "relevance_scorer": "neosift", **POLICY}


def stop(home: Path, port: int = PORT) -> bool:
    """Stop the server this install started: only the pid it recorded, and only while the
    server on the port reports that same pid (a stale file may name another process)."""
    pid_file = folder(home) / "server.pid"
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return False
    stopped = False
    if (health(port) or {}).get("pid") == pid:
        try:
            os.kill(pid, signal.SIGTERM)  # TerminateProcess on Windows
            stopped = True
        except OSError:
            pass
        for _ in range(20):  # Windows keeps the venv locked until the process is gone
            if health(port) is None:
                break
            time.sleep(0.25)
    pid_file.unlink(missing_ok=True)
    return stopped


def remove(home: Path) -> None:
    stop(home)
    shutil.rmtree(folder(home), ignore_errors=True)
