"""Prompt and reply hooks for AI tools beyond Claude Code and Codex.

    neocore host-hook <host> prompt   before the model sees a prompt: prints recalled memory in
                                      the host's own output shape (fail-open, never blocks)
    neocore host-hook <host> reply    after a reply: keeps the finished turn (``spool``) and
                                      starts a background sync

Each host sends its own JSON on stdin; ``EVENTS`` names the fields NeoCore reads (a dotted name
reads a nested field). A host that cannot add text to a prompt from a hook still gets memory
through the MCP tools, and its turns are still kept.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from typing import Any


def _first(event: dict[str, Any], *names: str) -> str:
    for name in names:
        value: Any = event
        for part in name.split("."):
            value = value.get(part) if isinstance(value, dict) else None
        if isinstance(value, str) and value:
            return value
    return ""


def _gemini_output(text: str) -> str:
    return json.dumps({"hookSpecificOutput": {"hookEventName": "BeforeAgent",
                                              "additionalContext": text}})


_BRACES = str.maketrans({"{": "\\u007b", "}": "\\u007d"})


def _cline_output(text: str) -> str:
    """Cline reads one JSON object from the hook's output, and its fallback parser counts braces
    even inside strings: the recalled text carries none (the escapes decode to the same text)."""
    return '{"cancel": false, "contextModification": ' + json.dumps(text).translate(_BRACES) + "}"


_CLINE_NOTICE = re.compile(r"<mode_notice>.*?</mode_notice>", re.S)
_CLINE_WRAPPED = re.compile(r"<(user_input|user_command)\b([^>]*)>(.*?)</\1>", re.S)
_CLINE_SLASH = re.compile(r'slash="([^"]+)"')


def _cline_prompt(text: str) -> str:
    """What the user typed, without Cline's own wrapping: the ``<mode_notice>`` it adds after a
    mode switch and the ``<user_input mode=...>`` or ``<user_command slash=...>`` envelope
    (attached files follow the envelope)."""
    text = _CLINE_NOTICE.sub("", text)
    found = _CLINE_WRAPPED.search(text)
    if not found:
        return text
    slash = _CLINE_SLASH.search(found.group(2)) if found.group(1) == "user_command" else None
    return f"/{slash.group(1)} {found.group(3).strip()}" if slash else found.group(3)


# Per host: the stdin fields NeoCore reads, and how its prompt hook adds text (None: it cannot;
# ``passes`` is what that hook prints to let the prompt through; ``clean`` strips the host's own
# wrapping from the prompt).
EVENTS: dict[str, dict[str, Any]] = {
    # BeforeAgent: prompt, session_id, cwd. AfterAgent adds prompt_response.
    "gemini-cli": {"prompt": ("prompt",), "session": ("session_id",), "project": ("cwd",),
                   "reply": ("prompt_response",), "output": _gemini_output, "passes": None},
    # beforeSubmitPrompt: prompt, conversation_id, workspace_roots. afterAgentResponse: text.
    "cursor": {"prompt": ("prompt",), "session": ("conversation_id",), "project": (),
               "reply": ("text",), "output": None, "passes": {"continue": True}},
    # UserPromptSubmit: taskId, workspaceRoots, userPromptSubmit.prompt. TaskComplete carries the
    # run's final text as taskComplete.taskMetadata.result; TaskCancel only ends the turn.
    "cline": {"prompt": ("userPromptSubmit.prompt",), "session": ("taskId",), "project": (),
              "reply": ("taskComplete.taskMetadata.result",), "output": _cline_output,
              "passes": None, "clean": _cline_prompt},
}


_SLASHED_DRIVE = re.compile(r"^/([A-Za-z]:[/\\])")


def _project(fields: dict[str, Any], event: dict[str, Any], *, fallback: bool = True) -> str:
    """The workspace the event names; else this process's cwd (``fallback``), or "". Cursor sends
    Windows folders as ``/c:/Users/...``: the slash before the drive is dropped."""
    project = _first(event, *fields["project"])
    for key in ("workspace_roots", "workspaceRoots"):
        roots = event.get(key)
        if not project and isinstance(roots, list) and roots and isinstance(roots[0], str):
            project = roots[0]
    project = _SLASHED_DRIVE.sub(r"\1", project)
    return project or (os.getcwd() if fallback else "")


def _prompt(fields: dict[str, Any], event: dict[str, Any]) -> str:
    prompt = _first(event, *fields["prompt"])
    return fields["clean"](prompt) if prompt and fields.get("clean") else prompt


def prompt_hook(host: str, event: dict[str, Any]) -> str | None:
    """The JSON printed for this prompt (None: nothing). Keeps the prompt for the reply."""
    from neocore.assistant import memory, spool

    started = time.monotonic()
    deadline = time.time() + memory.ASK_SECONDS
    fields = EVENTS[host]
    if fields["passes"] is not None:
        print(json.dumps(fields["passes"]), flush=True)
    prompt, replaced = memory._repair(_prompt(fields, event))
    prompt = prompt.strip()
    session = _first(event, *fields["session"])
    if not (prompt and session):
        return None
    spool.hold_prompt(memory.HOME, host, session, prompt, _project(fields, event))
    if fields["output"] is None:
        return None  # this host cannot add text from its prompt hook: memory comes over MCP
    transcript = spool.path_for(memory.HOME, host, session)
    found = memory.recall_for_prompt(host, prompt, session, str(transcript), started=started,
                                     deadline=deadline, request_id=uuid.uuid4().hex,
                                     replaced=replaced)
    if found is None or not found[0].get("text"):
        return None
    answer, remote = found
    output = fields["output"](answer["text"])
    print(output, flush=True)
    memory.confirm_delivery(answer, remote, started)
    return output


def reply_hook(host: str, event: dict[str, Any]) -> bool:
    """Keep the finished turn and sync it in the background. True when a turn was kept."""
    from neocore.assistant import memory, spool

    fields = EVENTS[host]
    session = _first(event, *fields["session"])
    reply = _first(event, *fields["reply"]) if fields["reply"] else ""
    if not (session and reply):
        return False
    prompt = _prompt(fields, event).strip() or None
    # A prompt held from the prompt event keeps the workspace that event named; the reply event
    # may name none, and this hook's own cwd is not the user's project.
    kept = spool.save_turn(memory.HOME, host, session, reply, user=prompt,
                           project=_project(fields, event, fallback=prompt is not None))
    if kept:
        memory.claude_stop_hook(session)  # the same detached sync (or upload) as Claude Code's
    return kept


def main(argv: list[str]) -> None:
    plugin = "--plugin" in argv  # run by a plugin's hooks, not by ``neocore setup``'s
    argv = [arg for arg in argv if arg != "--plugin"]
    if len(argv) != 2 or argv[0] not in EVENTS or argv[1] not in ("prompt", "reply"):
        sys.exit(f"usage: neocore host-hook {{{','.join(EVENTS)}}} prompt|reply [--plugin]")
    try:
        if os.environ.get("NEOCORE_DISABLED"):
            return
        if plugin and argv[0] == "cursor":
            from neocore import tools

            if tools.cursor_hooks_set_up():  # setup's own hooks keep this turn: once, not twice
                if argv[1] == "prompt":
                    print(json.dumps(EVENTS["cursor"]["passes"]), flush=True)
                return
        from neocore import update
        from neocore.assistant import memory

        update.touch_activity(memory.HOME)  # in use: an update waits (``neocore.update``)
        event = memory.read_event()
        if not isinstance(event, dict):
            return
        # A reply in progress holds any update back until its reply event (``neocore.update``).
        session = _first(event, *EVENTS[argv[0]]["session"])
        if argv[1] == "prompt":
            update.turn_started(memory.HOME, session)
            if argv[0] == "gemini-cli":
                update.record_turn_hooks(memory.HOME, argv[0])
            else:
                update.record_host(memory.HOME, argv[0])
            prompt_hook(argv[0], event)
        else:
            update.turn_ended(memory.HOME, session, update.process_started())
            reply_hook(argv[0], event)
    except Exception:
        return  # never block the host
