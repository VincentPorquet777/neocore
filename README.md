<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/VincentPorquet777/neocore/main/docs/assets/neocore-lockup-dark-bg.svg">
    <img src="https://raw.githubusercontent.com/VincentPorquet777/neocore/main/docs/assets/neocore-lockup-light-bg.svg" alt="NeoCore" width="420">
  </picture>
</p>

<!-- mcp-name: io.github.VincentPorquet777/neocore -->

[![test](https://github.com/VincentPorquet777/neocore/actions/workflows/test.yml/badge.svg)](https://github.com/VincentPorquet777/neocore/actions/workflows/test.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![VincentPorquet777/neocore MCP server](https://glama.ai/mcp/servers/VincentPorquet777/neocore/badges/score.svg)](https://glama.ai/mcp/servers/VincentPorquet777/neocore)
[![Paper DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25062251.svg)](https://doi.org/10.5281/zenodo.25062251)

### One local memory for Claude Code, Codex, Cursor, Cline, Gemini CLI and Hermes. Zero LLM calls on recall.

<p align="center">
  <img src="docs/assets/neocore-demo.svg" alt="Demo: on Monday you tell Claude Code to keep a database dump until Friday. On Tuesday you ask Cursor whether you can delete it; NeoCore's search returns Monday's line word for word, dated and marked as coming from Claude Code, in 16 ms with zero model calls, and Cursor answers: not yet." width="900">
</p>

```bash
pipx install "neocore-memory[embed]" && neocore setup
```
<sub>On Python 3.15, add <code>--python 3.14</code> to <code>pipx install</code>: onnxruntime, which the embedder needs, has no 3.15 build yet.</sub>

Tell one agent something on Monday; any of the others can quote it back on Tuesday, word for
word, with the date and the tool it came from. Everything lives in one SQLite file on your own
machine: no account, no API key, no cloud. `neocore setup` finds the AI tools you have and wires
them all up ([details](#quick-start-claude-code-and-codex)).
Want the same memory inside ChatGPT, Claude or Grok as well? Use the hosted
[NeoCore Cloud](#neocore-cloud-your-memory-in-chatgpt-claude-and-grok), or run the
[gateway](#your-memory-inside-chatgpt-the-gateway) yourself for ChatGPT.
Building automations? The [n8n-nodes-neocore](https://www.npmjs.com/package/n8n-nodes-neocore)
community node lets n8n workflows and AI Agents search and add to the same memory.

| | NeoCore |
| --- | --- |
| LoCoMo (10 conversations, 1,540 questions) | **87.5%** (gpt-4.1-mini reader) |
| LongMemEval-S (500 questions) | **89.6%** (gpt-4.1-mini reader, gpt-4o judge) |
| Governance: leaks under maximal pressure | **0 leaks** in 1,540 questions (an ungoverned store leaked on all 1,540) |
| Model calls per recall | **0**: p50 16 ms, offline, the question's embedding included ([check it](#evals)) |

All numbers come from this repository's code (`evals/`), run through the public package; the
only models are the benchmark's reader and judge. See [Evals](#evals) for the setup and the
honest caveats.

**Why not just a CLAUDE.md?** Keep it: a CLAUDE.md or AGENTS.md is the right place for the rules
you write down by hand. But every agent reads all of it, every time, and it only knows what you
remembered to write. NeoCore keeps what was actually said, across every agent and machine, and
brings back only the few lines this prompt needs.

## What it is

**Long-term memory for AI assistants that recalls only what the moment needs, and never what it
shouldn't.**

NeoCore gives every AI harness you use one memory: Claude Code, Codex, Hermes, Gemini CLI,
Cursor, Cline, GitHub Copilot CLI and opencode read and write the same memory of everything you
told them, on all your machines. Tell Codex something at your
desk; Hermes knows it on Telegram tonight. It can also be dropped into any assistant as a Python
library. Recall makes **zero LLM calls**: it is local,
takes milliseconds and costs nothing (the optional [NeoSift](#neosift-the-local-relevance-filter)
filter is a small local model on your graphics card, no API either). Every recalled line is quoted verbatim and dated, with a
receipt pointing to its source. Governance (who may see what, what was revoked, what was
corrected) is enforced at recall time, not left to the model.

## Why another memory?

The context window is small and your history is large. Most memory layers either stuff the
window with everything that matches, or call an LLM on every turn to decide what to remember and
recall. NeoCore starts from a different idea. Think of how a person remembers: you don't scan
your whole life to answer a question. You recall the few things this moment is about. You trust
that what you recall is still true, and you know what you were told in confidence.

- **Relevant, not just similar.** Hybrid recall (BM25 + local embeddings, fused) is spent on a
  byte budget in order of relevance. An optional relevance filter keeps only what helps with
  this prompt. A chat is never sent again what it already holds.
- **Newest wins.** A nightly "sleep" pass groups related facts and retires the stale ones
  ("the API runs v1.17" gives way to "the API runs v1.18"). A retired fact never arrives without
  what replaced it.
- **Learns from mistakes.** When something went wrong, a "Lesson:" is formed and shown first next
  time ("never deploy the worker while a job is running").
- **Governed by construction.** Scopes, revocation, audited erasure, edited messages (only the
  latest revision counts) and abandoned conversation branches are all filters applied before
  ranking. A fact is recalled only while *every* message it came from may be.
- **Exact and traceable.** Excerpts are verbatim slices of what was said. Their offsets point
  into the stored message. Relative dates are resolved (`last Friday [= 19 May 2023]`) and
  clearly marked as NeoCore's note, not speech.
- **One memory, every harness.** What you decided with Claude Code on Monday is there for Codex
  and Hermes on Tuesday, and the other way round. Every item says which AI and project it came
  from.
- **Knows you from the first message.** A new chat starts with a short briefing built from your
  facts: who you are, how you like to work, what you are working on.

## Quick start: Claude Code and Codex

```bash
pipx install "neocore-memory[embed]"
neocore setup
```

If your Python is 3.15, use `pipx install --python 3.14 "neocore-memory[embed]"`: onnxruntime,
which the embedder needs, has no build for 3.15 yet.

`neocore setup` does four things:

- downloads the bge-small embedder (~65 MB; for memories in other languages, `--multilingual`);
- adds a prompt hook and a stop hook to `~/.claude/settings.json` (merged, backup kept);
- adds an MCP server and the same hooks to `~/.codex/config.toml` (inside marked lines);
- writes `~/.neocore/config.json`;
- sets up any [other AI tool](#quick-start-gemini-cli-cursor-cline-copilot-cli-opencode) it finds on
  the machine.

Codex will ask you to trust the new hooks the first time they run. `neocore uninstall` removes
the hooks and keeps your memory. `neocore doctor` checks the install. Run
`neocore setup --dry-run` to see the plan first.

### Memories in another language

The default embedder reads English. If you write to your assistant in French, Arabic, Chinese
or any of about 100 other languages, use the multilingual one (multilingual-e5-small, ~135 MB):

```bash
neocore setup --multilingual          # on a new install
neocore embedder multilingual         # later; `neocore embedder english` switches back
```

On the same 20 memories written and asked in five languages, the right memory came back
within a 900-byte recall:

| Language | English embedder | Multilingual embedder |
| --- | --- | --- |
| English | 20/20 | 20/20 |
| French | 16/20 | 17/20 |
| Spanish | 16/20 | 17/20 |
| Arabic | 2/20 | 18/20 |
| Chinese | 9/20 | 20/20 |

Keep the English one if you write in English: on the 470 LongMemEval-S questions, all the
evidence reached the recalled context for 72.3% with the multilingual embedder against 74.0%
with the English one (some of it: 88.7% against 91.5%).

Switching drops the old model's vectors; the next syncs embed your memory again, a batch at a
time, and recall stays word-matched for what is not embedded yet (`--now` embeds it all at
once). NeoSift reads English, so prompts in other languages skip it and get unfiltered recall.
Which prompts count as English is a quick check, not a language detector: letters outside
ASCII and common words of about ten other languages. On 2,767 real English prompts it took one
(a pasted terminal log) for another language; a short prompt in a language it has no words for
can still be read as English and filtered.

### Or as a plugin

The same hooks and memory tools also come as a Claude Code plugin and a Codex plugin. Install
the package first (the plugins run the `neocore` command), then set up the memory folder
without touching your settings files:

```bash
pipx install "neocore-memory[embed]"
neocore setup --no-claude --no-codex
```

Claude Code:

```
/plugin marketplace add VincentPorquet777/neocore
/plugin install neocore@neocore
```

Codex:

```bash
codex plugin marketplace add VincentPorquet777/neocore
codex plugin add neocore@neocore
```

Pick one way per tool. If `neocore setup` already added its hooks, the plugin's hooks stay quiet,
so each prompt still gets its memory once.

Two more packages, for directories that don't accept hooks or a local server:

- [`integrations/openai`](integrations/openai): a skills-only plugin for the ChatGPT and Codex
  plugin directory (desktop only). Its get-started skill installs NeoCore with your go, then the
  memory tools and hooks above take over.
- [`Dockerfile`](Dockerfile): the memory server alone (MCP over stdio), for MCP directories and
  container clients. Memory lives in `/data`.

[PRIVACY.md](PRIVACY.md) says exactly what is stored and what leaves your machine; [TERMS.md](TERMS.md) has the terms of use.

After setup:

- **Every prompt** gets the memory that matters, as hook context, in well under a second. A warm
  local daemon serves it. A chat's first prompt also gets your briefing.
- **Memory tools** for the AI to look further on purpose: `neocore_search`, `neocore_open`,
  `neocore_timeline`, `neocore_facts`, `neocore_chats`, `neocore_profile` and `neocore_remember`.
  Use `kind=turns` on `neocore_search` for the original wording of a decision. The default lists
  facts first.
- **Chat cards:** when Claude Code compacts a chat, its summary becomes that chat's card, and
  every new chat is shown a short index of your other chats. See
  [Chat cards and threads](#chat-cards-and-threads-what-each-chat-is-about).
- **Every finished reply** starts a background sync. It reads new turns from Claude Code and
  Codex transcripts (prompts and final replies only; tool output is skipped and obvious secrets
  are redacted) and indexes them.
- **In the background**, your own Codex or Claude Code sign-in forms dated facts, runs sleep and
  writes lessons (see `neocore.llm`). No API key is needed. Nothing is sent anywhere else.
- **Relevance filter (NeoSift):** on a machine with a graphics card, setup installs
  [NeoSift](#neosift-the-local-relevance-filter), NeoCore's own small model that keeps only the
  memories that help with this prompt. It is free and local. Without a graphics card, set
  `OPENROUTER_API_KEY` before `neocore setup` to use a small hosted decision model instead
  (~$0.0007 per prompt), or recall injects its top matches within the budget.
- **Help improve NeoSift (opt-in):** setup asks once whether to share prompts and recalled
  memories to train NeoSift. It is off unless you say yes. See
  [what is shared](#help-improve-neosift-opt-in).

Useful commands:

```bash
neocore recall "how did we deploy the worker last time"
neocore status            # counts and configuration
neocore stats --days 7    # live relevance, latency, errors, and prompt cost (below)
neocore forget claude-code:<session-id>   # erase a conversation for good (audited)
neocore forget claude-code:<session-id> --dry-run   # what it would delete; changes nothing
neocore sift status       # NeoSift: installed, graphics card, in use
neocore share status      # opt-in sharing: on/off, rows waiting and sent
```

Recall makes no model call, but the answering model still reads what it adds, and where that
text sits decides whether the host's prompt cache survives. NeoCore attaches it to the newest
message, after the stable system prompt, so the cached prefix is untouched. `neocore stats`
shows the real price under `prompt_cost`: per host, the memory that actually reached a chat
(estimated tokens) next to the fresh input, cache reads and cache writes Claude Code and Codex
recorded for their model calls in the same days. It reads only their usage counts, never the
conversation text.

## Chat cards and threads: what each chat is about

Recall finds what a prompt mentions. A chat card says what a whole chat is for: its goal, where
things stand, the decisions, what comes next. Any AI can read the cards of your other chats, so
"carry on with the billing work" in a new chat starts from the right place.

- **Claude Code cards cost nothing.** When Claude Code compacts a chat, its `PostCompact` hook
  saves the summary it just wrote as the chat's card. No model is called. `neocore setup` adds a
  short recipe to `~/.claude/CLAUDE.md` (between marked lines) so the summary is written as a
  card: goal, state, to-do, your instructions, decisions, results. If your CLAUDE.md already has
  its own NeoCore card recipe, it is left alone. `neocore uninstall` takes the recipe out.
- **Every new or compacted chat** gets an index of your other recent chats (title, time, card id;
  no card text) from the `SessionStart` hook. Codex gets it on a chat's first prompt and on its
  first after each compaction. The AI opens a card with `neocore_open id=<card id>` (a chat key
  or session id works too; `id=thr_...` opens a thread), which also lists what changed after the
  card was written (results first, then plans). `neocore_chats` leaves out the chat that asks.
- **Recall reads the chat's own card only for "give me an update".** Prompts that ask for the
  overall picture ("what's the latest?", "catch me up") also search with the card's goal, so
  the answer is about the chat's subject rather than the last reply's side topic. No other
  prompt reads a card, and no card is injected. Off: `"card_context": false`.
- **Private like the messages.** A card has its chat's scope and is read only within the
  reader's scopes. It is hidden while a message of its chat is withdrawn. Forgetting a message
  deletes its chat's cards, and that chat never gets a card again. It also deletes, whole, every
  thread that drew on it (a fact from it, its chat's card, or a story citing either), even one a
  running pass was about to save; a thread whose every source is withdrawn is hidden.
- **Codex cards are opt-in** (`"codex_cards": true` in `~/.neocore/config.json`). Codex keeps
  no summary a hook can read, so each Codex compaction starts one background writer that makes
  one call to your configured background model. Caps per machine and day: 15 cards and about
  1,000,000 tokens (`codex_card_limit` and `codex_card_tokens` can lower them). A chat with
  nothing new since its card costs no call, and one chat has one writer at a time. Every call is
  counted in `~/.neocore/cards-codex/ledger.jsonl` before it is made, so writers running at once
  never pass the caps together. Before the chat is read, memory is asked about it: a chat with
  a forgotten or withdrawn message is never sent to a model. On a memory server the server
  answers (and gives the chat's previous card); a server that cannot be asked means no card
  that time.
- **Threads** (`"chat_threads": true`; enabled by a fresh `neocore setup`, existing explicit
  choices preserved) follow one subject across chats (a project, a customer, a person) with
  its story in time order. First-install catch-up runs on ordinary syncs at any hour **until
  every qualifying story is written**, without a token, map-call or story-call budget.
  `"first_install_catchup": false` disables it. Progress and approximate token usage survive
  restarts; old `catchup_tokens` settings and exhausted-budget markers no longer stop it.
  Three bad-answer failures or interrupted pending attempts for a story or map batch cause it
  to be skipped and reported in `neocore status` / `doctor` and `thread_state`'s `catchup_attempts`,
  so one bad input cannot block healthy work or retry forever. The input identifiers, attempt
  counts and error types are stored, not model prompts or raw error messages.
  CLI non-zero exits (including usage limits, sign-in and credit errors), the no-model switch,
  network/timeouts/HTTP errors and replies with no JSON mean the **model is away**, not that
  the input is bad. Transient errors get the bounded retries below first. If still away,
  catch-up stops the sync, keeps each input's preceding failure count, drains in-flight
  successes and starts no new calls. Its shared durable wait is 15, 30, 60, 120, 240, then
  360 minutes (6 hours maximum), reset by the first successful answer. An in-flight success
  cannot cancel the wait just set by an away stop. Syncs and forced catch-up passes make
  no catch-up model calls while waiting; status shows the deadline. Restarting preserves the wait,
  which starts when the failed call ends, even if the call itself took a long time.
  Every loop also ends the sync if a pass made calls without storing a new story, processing
  a new name (including rejection), or newly skipping an input. Repeated old skips do not
  count as progress; receipt counters alone cannot keep the loop running.
  No model calls happen when nothing needs writing. After catch-up finishes (with any failures
  explicitly reported), normal caps apply: one pass a night (from
  `thread_hour`, default 3 local time), capped at 1 map call, 6 story calls and about 120,000
  tokens (`thread_map_calls`, `thread_story_calls` and `thread_tokens` can lower them); the caps
  are per night, shared by every pass that night, `neocore threads --run` included. A night
  with nothing new costs no model call. A model that fails is not asked every night, even when
  new material arrives every night: the next call waits 1, 2, 4, then every 7 nights until it
  answers, and after 4 failures the same material waits for something new as well. Reading the
  map and stories costs none. Overlapping passes skip under a nonblocking scope lock;
  manual runs and clearing the map preserve failure waits and the day's spent budget.
- **Existing summaries catch up too.** The first sync reads the compaction summaries already
  present in Claude Code transcripts (`isCompactSummary`) and Codex rollouts (`compacted`).
  They become redacted `host_summary` cards locally, without calling a model or needing the
  optional Codex card writer. Up to 32 MiB of transcript lines are scanned per sync; independent
  offsets resume interrupted scans, including transcripts ingested before upgrading. Unchanged
  files are skipped. Helper/tool sessions, scratch projects, forgotten chats, withdrawn messages
  and material from another audience cannot supply these cards. Legacy erasure restrictions
  remain in force. Connected devices run this scan too: they use the existing cards check call
  and upload/outbox, under the server key's scope. The server must affirm historical-summary
  checks before any card text is sent; an older or unavailable server leaves the exact summary
  checkpoint pending for a later sync. The server checks privacy again in the save transaction.
  Tools-only connections send none. Connection/erasure generations bind checkpoints and queued
  cards; changing the destination cannot reuse the preceding destination's scan offsets.
  An outbox item alone does not advance a backfill checkpoint: server acknowledgement does.
- **Stories stay useful while catching up.** Threads with the most unseen sources go first;
  a story too large for a nightly allowance does not block smaller ones. By default **six story
  calls run concurrently** (`thread_workers`, 1 for serial, up to 32); mapping stays single.
  Transient failures and rate limits retry with waits of 2 then 4 seconds, at most three
  attempts, honoring numeric provider Retry-After guidance up to 60 seconds and rechecking
  source authority before each call. Nightly retries still spend the same
  nightly caps. One coordinator saves completed stories immediately and drains in-flight
  successes before releasing the scope lock on interruption; a restart resumes missing work.
  Nested JSON/`structured_output` wrappers are removed before any story is saved. A story over
  6,000 characters gets one shortening request (subject to the same retry/authority rules);
  if still too long, only complete sentences inside the limit are kept. If no sentence fits,
  it is skipped and reported instead of saving a broken fragment. Claude CLI uses **Sonnet** for both map and story
  calls (`thread_model` changes it), while facts and other backends keep their own models.
  Each prompt mentioning a thread can carry its story plus up to three newest unseen facts,
  with those facts placed first and labelled as taking precedence. The thread block is at most
  1,800 UTF-8 bytes and shares recall's overall byte limit. It checks current scope and source
  authority, including facts that arrived after the last map pass or have older event dates.
  `neocore status` and `neocore doctor` show catch-up progress and approximate tokens used, including reservations
  left by an interrupted call. Usage is estimated from prompt/answer text, not provider billing
  or CLI cache-token metering. Catch-up's finite-input failure guards and normal nightly
  failure backoff are separate; no model is used as a polling timer.
- **On a memory server**, a card the server cannot take (away, a slow tunnel) waits in
  `~/.neocore/cards-outbox/` and is sent on a later hook run: at most 20 wait, each for 5 tries
  or 7 days. Cards are redacted before they wait on disk. Forgetting a chat deletes its queued
  cards; disconnecting deletes the whole queue. No timer runs for it.

```bash
neocore chats             # your recent chats with a card, newest first
neocore chats --query billing   # the chats whose card matches
neocore card card_0123abcd...   # one card and what changed after it (or a chat key or title)
neocore threads           # the thread map; `neocore threads NAME` opens one
neocore threads --run     # one capped pass now (model calls, within the night's caps)
neocore threads --clear   # delete the map and its stories
```

`neocore forget CHAT` also deletes cards of a chat with no stored messages and prevents new
cards for that chat. Server administrators can do the same with `server forget --erase`.
To remove a subject from cards, forget its messages or chat; fact-only forgetting with
`--keep-sources` leaves those messages and their host-written cards readable.
On a connected device, forget goes to the authoritative server. If it is unavailable, a
durable local tombstone blocks message and card uploads while acknowledgement is pending;
ordinary sync retries the erasure. Both forget commands also scrub local copies. Queued cards
are bound to the server, SSH destination and key identity, and are dropped on authority changes.
SSH forwards must have a verified owning process and destination before any key or payload is
sent, including after connecting the socket. SSH URLs use `127.0.0.1`; legacy or unowned
listeners are refused. Reconnecting stops only forwards whose ownership can be verified.
Each memory-server request has a total limit of ten seconds, including DNS, tunnel preparation
and queue-lock waits; a queue drain shares one allowance across its requests.
Temporary-folder chats are skipped. Claude Code's resume instructions around a compaction
summary are removed when saving or reading its card; the card's own discussion is kept.

Upgrading a prototype thread map without naming-source records discards that derived map.
It rebuilds only when new material arrives, within the existing caps and failure waits.

When a 0.3.x upgrade finds erasures it cannot attribute, cards are blocked for pre-upgrade
chats and chats without a verified post-upgrade host session start; a fresh summary or later
turn cannot unblock them. New host sessions are unaffected; explicitly permit one quarantined
chat with `neocore cards allow HOST:SESSION`, or reverse it with `neocore cards block HOST:SESSION`
(both decisions are recorded; neither overrides a forget; for a server, set `NEOCORE_HOME` to
its memory folder and run there).

Off switches: `"chat_cards": false` (no cards saved or shown), `"codex_cards": false`,
`"chat_threads": false`. `NEOCORE_DISABLED=1` stops them all.

For development, the Hermes plugin's lock points at this checkout's matching package through
`tool.uv.sources`, so an unpublished release can be verified without fabricated PyPI hashes.
Its published dependency requirement remains `neocore-memory[embed]>=0.4.4,<0.5`.

## Rules check: your standing rules, at the moment of action

Recall finds what a prompt is about. A rule such as "never force-push" has to hold when nobody
mentions it, so the rules check looks at what the AI is about to do instead: a tool call about to
run, or the reply about to end its turn. It makes no model calls; each check is a few regular
expressions with a 2-second limit, and any error lets the AI carry on.

```bash
# hold a matching shell command once, with your words, so the AI checks it against the rule
neocore rules add no-force-push --statement "Never force-push; open a pull request instead." \
  --tool @shell --input 'git\s+push\b.*--force'
# send a reply back once if it breaks the rule
neocore rules add ticket --statement "End every reply with the ticket number, like [T-123]." \
  --require '\[T-\d+\]\s*$'
# list it at every session start
neocore rules add spelling --statement "Use British spelling." --standing

neocore rules list        # every rule and whether it is live
neocore rules check --tool Bash --input "git push --force origin main"   # dry run
neocore rules stats       # how often each rule fired, and what the AI did next
neocore rules off         # pause it (no settings change); `neocore rules on` to resume
```

- **Hold once** (`--tool`/`--input`): the first matching tool call in a turn is stopped with the
  rule and your words; if it still fits the rule, the AI runs it again and it goes through.
  `--mode note` lets it run with the rule as a reminder instead (Claude Code). Tool families:
  `@shell`, `@write`, `@agent`, `@browser_builtin`, `@browser_chrome`.
- **Send back once** (`--forbid`, `--require`, `--max-words`, `--max-items`, with `--when` and
  `--unless`): at most once per turn of yours, never in a loop.
- **No rules, no hooks.** `neocore setup` adds the rules hooks only while you have rules, and only
  the events they need; `neocore rules add`, `remove` and `build` keep them in line on every host
  NeoCore is set up on. `neocore uninstall` removes them with the others.

Rules live in `~/.neocore/rules/rules.source.json`; edit it by hand and run `neocore rules build`.
Only records `build` stamped ever fire. A rule can quote you from a transcript
(`--words "..." --source FILE --line N`, or `owner_source` in the file); the build refuses it
unless your words are on that line word for word. Every firing is logged locally in `~/.neocore/rules/log.jsonl`.

### Learnt rules: the corrections you keep making

You should not have to write every rule yourself. When you correct an AI ("write names in full,
no abbreviations"), it reports the correction with the `neocore_feedback` memory tool, in the
same turn and with no extra model call. Everything after that is counting and dates:

- **Learnt** once two different conversations make the same correction. From then on the rule
  rides with the briefing at the start of every chat, on every AI sharing the memory.
- **Confirmed** when an AI reports it applied, or you correct it again in another conversation.
  That second correction is also counted as "broken 1x", and the briefing lists the most broken
  rules first, because a rule that keeps being broken needs the most attention.
- **Retired** when nothing touches it (45 days while learning, 180 once confirmed), when you say
  the opposite in two conversations, when it is reported out of date, or when you reject it.
  `neocore prefs pin ID` keeps a rule from expiring.

```bash
neocore prefs list          # rules in force (--all: retired ones, and corrections still counting)
neocore prefs add "client emails" "Use British spelling in client emails."
neocore prefs pin pref-1a2b3c4d5e
neocore prefs reject pref-1a2b3c4d5e
neocore prefs log           # every change, oldest first
```

Learnt rules live in `~/.neocore/preferences.json`, with every change in
`preferences.log.jsonl`. On a shared memory server each rule stays in the memory its
corrections came from.

## Change log and undo

Every change to what the memory knows is listed in `~/.neocore/changes.jsonl`: each background
pass that formed facts, slept, wrote lessons or refreshed the briefing (with the facts it added
and the files it changed), each note an AI was asked to remember, each `forget`, and each undo.

```bash
neocore changes           # newest last, learnt-rule changes included
neocore undo --list       # passes that can be taken back
neocore undo RUN          # delete the facts that pass added and restore the files it changed
```

Undo never touches what you said (the turns themselves); `neocore forget` deletes those for good.
The undo runs are kept: forget takes out of them only what would bring the forgotten text back
(facts an undo would put back, a forgotten message to restore, briefings and learnt-rule quotes
resting on it), and every other undo still works. An undo waits for a forget that is running
(and a forget for an undo). It puts back no briefing resting on a message or fact no longer
live, and no verdict or date on a fact gone for good; a fact a correction withdrew keeps its
verdict and dates, so undoing that correction brings it back with them. Passes are undone
newest first when they changed the same files. The copies cost no disk space until a file
changes (hard links), and the last 30 passes are kept.

## Hygiene and corrections

```bash
neocore hygiene                          # report only, no model call
neocore hygiene --apply                  # merge same-wording duplicates (one undoable change)
neocore correct FACT_ID                  # what rests on this fact
neocore correct FACT_ID --to "The memory server listens on 8795." --apply
neocore correct MESSAGE_ID --apply       # withdraw a wrong message and the facts formed from it
```

Fact and message ids are the ones `neocore_search` and `neocore_open` show your AIs.

- **`hygiene`** lists facts with the same wording that are not merged yet, facts on the same
  subject that give different values (a port, a version, an amount) where nothing yet says which
  is current, and learnt rules on overlapping topics. Only duplicates are ever changed.
- **`correct`** first shows the blast radius: the facts formed from the same messages, the lessons
  among them, and whether the briefing uses any of them. With `--apply` a fact correction is stored
  as a note plus a new fact, and the wrong fact is marked replaced by it (recall shows the
  correction beside it). A withdrawn message takes its facts out of recall at once.
- Both go through the change log: `neocore undo` takes a correction back, a withdrawn message and
  its facts included, without a model call.

Measured on a real memory of 17,323 facts that the background pass (sleep) already tidies: the
report took 2 s and flagged nothing. Against the 1,563 pairs sleep's model had judged replaced,
the value check would have caught 6; lowering its threshold to catch 33 mostly flagged different
projects that happen to carry different version numbers. So it is a free safety net, strict on
purpose, for memories without sleep; it does not replace sleep.

## Why did my assistant still say that? `neocore inspect`

```bash
neocore inspect last                     # what the last answer was given, and where each piece came from
neocore inspect "which port does the memory server use"   # a fresh recall, as a new chat gets it
neocore inspect --list                   # recent answers that were given memory
neocore inspect --correct MESSAGE_OR_FACT --to "It listens on 8795." --apply "QUESTION"
neocore inspect --forget MESSAGE_OR_FACT --reason "wrong" --apply "QUESTION"
neocore viewer                           # the same as a page, on this computer only
```

No model is called by any of it. Each recall notes the question and the ids it supplied in
`answers.jsonl` (never the memory text; `"answer_log": false` in `config.json` turns it off).
`inspect` shows each supplied message with its chat, assistant, project and date, then what
was built on it: the facts formed from it, the same claim formed again from other chats, the
facts it replaced, the briefing using it, date ranges, learnt rules and why records. `--json`
prints all of it.

Correct and forget cascade through everything derived. Every fact citing the message is
withdrawn, including facts other messages also support (the safe choice: they are listed for
review instead of kept with a citation missing). The same claim formed elsewhere goes too, the
older facts it replaced point at the correction, and briefings built on it are removed until the
next sync. Without `--apply` you see the plan; with it you get a receipt: the question recalled
before, then again from a reopened memory with its index brought up to date, and "it holds"
only if nothing withdrawn and none of its wording comes back. A correction is undoable
(`neocore undo`); forget is permanent and also clears local copies quoting the text (pending
checks, the opt-in NeoSift queue, the answers log, learnt-rule quotes). The same claim formed
from other conversations is deleted with it, and only that can be put back: forget prints the
`neocore undo <run>` that does it. Limits, so a common phrase never blanks an unrelated copy: a
message under 12 characters (ignoring spacing, case and punctuation) is not blanked from other
copies; in other chats a quoted fragment under 6 words (or a forgotten message under 6 words)
is not blanked; and wording a message you keep also holds is kept, since the copy may quote
that message.

`neocore viewer` serves the page on 127.0.0.1 at a random port with a token made for that run,
refuses requests without it, loads nothing from the internet and stops after 30 idle minutes.
It cannot verify what lives outside NeoCore and says so: chats that already received the text,
summaries a host keeps itself (Hermes), and exports or backups made earlier.

## When a fact holds

Every fact has a range: from the day it happened until the day a newer fact replaced it, or
until a date set for it. Your AIs can see it and ask about it:

- `neocore_facts` with `as_of: "2026-11-05"` lists what held that day, facts replaced since
  included; without it, facts that were replaced or whose end date has passed are left out.
- `neocore_open` on a fact says "Holds: from 2026-11-01 to 2026-11-09 (replaced by fact_…)".
- `neocore_remember` takes `from` and `until` for things that only hold for a time ("the office
  is closed until 2 January", "the new price applies from 1 December"); recall marks them
  `(until …)`, `(from …)` or, once past, `(ended …)`.

```bash
neocore valid FACT_ID --until 2026-12-31   # or --from DATE, or --clear; undoable
```

Ranges come from what the memory already has, with no model call: on the real memory above,
sleep's verdicts give about 1,660 facts an end date. Set dates live in `validity.json`, which
the change log, undo and backup all cover.

## Read it, keep it: Markdown export and one-file backup

```bash
neocore export ~/NeoCore-vault     # Markdown notes; open the folder as an Obsidian vault
neocore backup ~/neocore-2026-11-19.zip
neocore restore ~/neocore-2026-11-19.zip [--force]
```

- **Export** writes the briefing, learnt rules, lessons, the current facts by month and one note
  per conversation; each fact links to the conversations it came from. Withdrawn and forgotten
  messages, and the facts resting on them, are left out. Exporting again replaces only the
  notes NeoCore wrote, so notes you add in the same folder stay. The memory itself stays in its
  database: the export is for reading, searching and keeping.
- **Backup** is one zip: a consistent copy of the database, taken while your AIs keep working,
  and the files that hold what the memory knows, each with a SHA-256. Downloaded models, keys
  and device links are left out. **Restore** checks every hash first, stops NeoCore's own
  daemon, and moves the files it replaces aside instead of deleting them.
- A backup is your own file: `neocore forget` cannot reach into backups made before it.

## Bring your past conversations: `neocore import`

Your old chats can come into NeoCore. Then Claude Code, Codex, Hermes or any other assistant
that shares the memory can quote them back, with the date they were said.

```bash
neocore import chatgpt ~/Downloads/chatgpt-export.zip --list   # what is in it
neocore import chatgpt ~/Downloads/chatgpt-export.zip          # preview: nothing is written
neocore import chatgpt ~/Downloads/chatgpt-export.zip --yes    # import it
neocore import claude ~/Downloads/claude-export.zip --only "bike repair" --yes
neocore import claude-mem --since 2025-01-01 --yes             # reads ~/.claude-mem
```

- **Sources.** A ChatGPT data export, a Claude.ai data export (the ZIP, the unpacked folder, or
  its `conversations.json`), and the claude-mem plugin's store (`~/.claude-mem/claude-mem.db`,
  or `CLAUDE_MEM_DATA_DIR`).
- **Choose.** `--list` shows each conversation with its id, dates and message count.
  `--only` takes an id or words from a title, and can be repeated. `--since` and `--until`
  take dates; a prompt and its replies always come in together.
- **Preview first.** Without `--yes` nothing is written, not even a new memory file. You see the
  counts, the date range and a few sample lines.
- **Safe to run again.** Each message keeps its id from the export, so a second run adds
  nothing. A newer export adds only what is new, and a reply you regenerated since replaces the
  old one in recall. When you edited a prompt since, the turns of the old branch are set aside
  (kept, but out of recall); they come back if a later export shows that branch again. Dates
  given with `--since` or `--until` never set aside a turn the chat still shows. A message you
  forgot never comes back, and one you withdrew stays withdrawn, whatever export, branch or
  dates you import.
- **What comes in.** The words you and the assistant said, with the original times. For
  ChatGPT, only the branch the chat showed (an edited message leaves the old branch out), and
  voice-mode transcripts as text. Images, files, tool calls and their output, and hidden
  reasoning are skipped and counted; a prompt with no words (only an image, a file or a
  recording) still opens its own turn, so its reply stays apart, but nothing is stored for it.
  Secrets are scrubbed as for live capture, and a broken character (half of an emoji) is
  replaced.
- **claude-mem.** Opened read-only. Your prompts come in as yours. Its observations and session
  summaries come in as notes from claude-mem, labelled `[claude-mem observation]` and
  `[claude-mem session summary]`. A prompt NeoCore already captured from Claude Code, word
  for word, is not stored twice. The reader follows claude-mem's `SessionStore` tables (`sdk_sessions`,
  `user_prompts`, `observations`, `session_summaries`, old and new column names). It looks the
  columns up and skips what it cannot find.
- **Governed like the rest.** Each conversation is stored as `import:chatgpt:<id>` (or
  `import:claude-ai:`, `import:claude-mem:`), in the `internal` scope (`--scope` to change).
  Recall labels it, for example `ChatGPT (imported)`. Revoke or forget it like any
  conversation; `neocore forget 'import:chatgpt:*'` removes a whole import, and forgotten
  messages stay forgotten if you import again.
- **On a memory server.** A device connected with `neocore connect` recalls only from the
  server, so import refuses there (`--list` still works). Run it on the server, with
  `NEOCORE_HOME` set to the server's memory folder (`~/.neocore/server` by default) and
  `--scope` set to a scope your keys read.
- **No model, no network.** The import and recall make no model calls and no network calls.
  Big exports are read one conversation at a time; attachments are never opened (a 205 MB test
  export previewed in 10 s using under 40 MB of memory). If background facts are on, later syncs
  form facts from these messages a few batches at a time with your model. `--no-facts` keeps the
  messages that run adds or brings back out of that, and the mark stays with them when they are
  set aside and come back. A turn that is set aside loses its facts; if it comes back, they are
  formed again (the import says so), unless its messages carry that mark. A reply stored again
  when you switch the chat back to it is the same message: it keeps its facts and its mark,
  and the import says when it kept the mark. Only new text, such as a newly regenerated reply,
  arrives with no mark: facts are formed from it unless that import also uses `--no-facts`,
  and the import's `Facts:` line counts it.

### Check it stays local: `neocore doctor --network`

```bash
neocore doctor --network
```

It makes a throwaway memory with your settings. Then it captures a turn, imports a small sample
export and recalls a dated quote from it. Meanwhile every network call and every program start
that Python makes in that process is blocked and counted. You should see `0 outbound connections`. If your
relevance filter uses the hosted scorer, the check says so, because that scorer is online by
design. On a device connected to a memory server it names the server and fails: each prompt
goes there for recall. This tests NeoCore's own code paths. It does not audit the whole machine or other
programs.

## NeoSift: the local relevance filter

Recall finds candidates by words and meaning, but many of them only share words with the
prompt. NeoSift is a 32M-parameter cross-encoder that reads the prompt, the end of the turn
before it and each candidate memory, and gives the chance that the memory would help. Only the
best are injected (score >= 0.4, at most 12).

It was trained on real coding-assistant prompts whose candidate memories were graded by frontier
models. The current model, Version D, was tested against the one before it (round 10) on 337
later prompts from one heavy user that neither had seen, graded by GPT-6.1:

| 337 unseen prompts | Version D | Round 10 |
| --- | --- | --- |
| Of the best five memories, share in its top five | **73.8%** | 69.4% |
| Ranking useful above useless (1.0 is perfect) | **0.845** | 0.821 |
| Injected per prompt at the default cut-off | 8.5 | 8.9 |
| Share of the injected memories that were useful | **68.5%** | 63.1% |

A hosted model still ranks better. On a separate locked test of 192 prompts, by the same
top-five measure:

| Scorer | Where it runs | Top five |
| --- | --- | --- |
| TypeSafe Jev 1.14 | hosted, paid per prompt | 82.9% |
| **NeoSift Version D** | **your graphics card, free** | **76.3%** |
| NeoSift round 10 | your graphics card, free | 67.5% |

The weak spot is a prompt that needs no memory: only 11 of the 337 were like that, and Version D
still injected something on 8 of them (round 10 on 5).

**It runs on your graphics card.** One prompt (48 candidates) takes 0.07 s on an RTX 3080.
`neocore setup` installs it when it finds an NVIDIA card or Apple silicon, and only if a speed
check passes:

```bash
neocore sift install      # or: neocore setup (does it when a graphics card is found)
neocore sift remove
```

It lives in `~/.neocore/sift`: its own Python environment (torch, transformers, ~2-3 GB), the
pinned model (~120 MB, hash-checked) and a server on `127.0.0.1` that keeps nothing. If it ever
cannot answer in time, that prompt gets unfiltered recall instead of none.

When a NeoCore update brings a new model, NeoSift moves to it by itself in the background: it
downloads the model, times it beside the one in use, and switches only if that passes. Your
cut-offs keep their meaning. `NEOCORE_NO_UPDATE=1` stops this too, and `neocore sift status`
shows which model you have.

NeoSift was trained on English prompts: in other languages round 10 let only 8-9 of 20 needed
memories through (English 18), so a prompt that is not in English skips it and gets unfiltered recall. NeoSift is
fine-tuned from [Ettin](https://huggingface.co/cross-encoder/ettin-reranker-32m-v1)
(Apache-2.0); see [NOTICE](NOTICE).

## Help improve NeoSift (opt-in)

NeoSift gets better with more real prompts. `neocore setup` asks once:

> Help improve NeoSift? If you say yes, NeoCore sends the prompts it recalls memory for, the
> end of the turn before each, the memories it offered and their scores, encrypted, to the
> NeoCore team. An AI model grades them
> and they are used only to train NeoSift, which outputs scores and cannot reproduce text. Your
> content is never used as knowledge, shared or sold. It is stored encrypted so future versions
> keep learning from it. Off by default. Stop any time with `neocore share off`, or remove
> everything you sent with `neocore share delete`.

What that means exactly (the code is [share.py](src/neocore/assistant/share.py)):

- **Sent:** the prompt, your previous message (first 600 characters) and the end of the
  assistant's previous reply (last 800 characters), which is what NeoSift reads, and the
  memories recall offered with their scores, after NeoCore's usual secret redaction. Never the
  reply to the prompt, tool output or whole conversations. Prompts of fewer than three words
  are skipped (nothing to learn from), and at most 300 rows a day.
- **How:** compressed, over HTTPS, in small batches, at most every six hours. On arrival each
  batch is encrypted with a key that only our training machine holds; the receiving service
  cannot read it back, and it keeps a batch only until the training machine has collected it.
  `neocore share off` also drops rows not yet sent.
- **Used for:** grading by an AI model and training NeoSift. Nothing else.
- **Deleting:** your install sends with a random secret id (in `~/.neocore/share/id`; we store
  only its hash). `neocore share delete` deletes everything sent with it, including rows already
  collected for training (within a day), turns sharing off and starts a new id.

## One memory across machines

Run the memory on one always-on machine (a home PC or a small VPS) and connect every other
machine to it. Tell Claude Code on your laptop something once; Codex on your desktop knows it in
its next chat's first message.

```bash
# on the machine that keeps the memory
neocore server init --person alex --device laptop --device desktop
# on each device, with the key file that device was given
neocore connect --url https://memory.example.com --key-file laptop.key
```

Each device has its own key, stored hashed on the server and revocable at once. Keys carry
scopes, so one server can keep separate memories that never mix. Nothing is lost while the server
is away: a device's transcripts are its queue. Admin commands (`neocore server scopes`, `audit`,
`export`, `forget`) never show memory text unless asked to export it. One-command installers for
Linux, macOS and Windows are in `scripts/install/`. Full guide:
[docs/shared-memory.md](docs/shared-memory.md).

## Your memory inside ChatGPT: the gateway

`neocore gateway` is a small read-only service that lets ChatGPT (as a custom MCP server) and
other OAuth MCP clients search and read your memory. You approve each app with a passphrase on
your own consent page, only read tools are exposed (never write), tokens are stored hashed, every
request is audited without its content, and `neocore gateway revoke` cuts an app off at once.
What an app reads goes to that app's provider. Setup, the HTTPS options and the ChatGPT steps:
[docs/gateway.md](docs/gateway.md).

## NeoCore Cloud: your memory in ChatGPT, Claude and Grok

Rather not run a server? [NeoCore Cloud](https://aiforge.uk/cloud) is the hosted option: the same
memory kept on our server, one link for your AI apps, and your own computers adding their chats
with `neocore connect`. The apps can search and read your memory; they cannot add to it or change
it. NeoCore itself needs no account: Cloud is optional.

**Grok** (new, 16 Dec 2026, checked end to end on grok.com):

1. On [grok.com](https://grok.com), open your account menu, then **Settings** and **Connect Apps**.
2. Choose **Add a custom connector**, give it a name, paste `https://cloud.aiforge.uk/mcp` and
   press **Add MCP**.
3. Sign in to NeoCore Cloud when asked, and approve.

ChatGPT (**Add custom MCP server**) and Claude (**Settings**, **Connectors**, **Add custom
connector**) take the same link. What an app reads goes to that app's provider.

## Why records: what was tried, shown before anyone changes it

A lesson says something went wrong. It does not say what was tried, what the fix protects or
how it turned out, so the next AI can repeat a fix that already failed, or take a safeguard for a
bug and remove it. Google DeepMind's Self-Improvement Memory work (Nov 2026) found that
"problem only" memory can do worse than none, and that what carries improvements across models
is the record of the change: root cause, rationale, the predicted outcome and the observed one.

A why record keeps exactly that, anchored to the files or names it concerns. When Claude Code is
about to edit an anchored file, or run a command that changes it, that action is held once with
the matching records as the reason, so they are read before anything changes; running it again
goes through. Once per record per session, zero model calls. Reading a file, or writing a
document that only mentions it, never triggers them. An anchor `A + B` needs both parts
(`Remove-Item + neocore-wt-` is deleting a worktree, not working in one). This uses the
before-action hook that `neocore setup` installs; the Claude Code plugin alone does not add it.

```bash
neocore why add --anchor scripts/deploy.sh --anchor IDLE_MIN \
  --change "Deploy waits until the gateway has been idle 10 min" \
  --cause "A restart mid-conversation dropped the reply in progress" \
  --why "Never deploy into a live conversation" --expect "No lost replies"
neocore why observe w-1a2b3c4d held "b152: busy customers waited, no lost replies"
neocore why for scripts/deploy.sh   # what an AI would be shown
neocore why capture .               # from commits with Why: / Cause: / Expect: lines
```

`capture` also marks a change failed when a later commit reverts it. Records from every AI share
one file, so a fix Codex made is explained to Claude Code before it touches the same code. The
evaluation (`evals/why/RESULTS.md`) replays real incidents with no memory, the problem only, the
change only, and the full record. Over 16 runs where the obvious fix would undo a safeguard, the
agent kept it 4 times with no memory, 10 with the problem only, 12 with the change only, and 16
with the full record. It still made the change when the safeguard's reason had gone.

## Updates

NeoCore keeps itself up to date the way Claude Code and Codex do, without ever interrupting a
conversation.

**When it looks.** Once a day the background sync (the one your assistant's Stop hook and MCP
server already run, with no model call) asks PyPI's index which `neocore-memory` releases exist.
The request carries nothing but the package name. Only stable releases (`0.4.0`, never
`0.4.0rc1`) that are not yanked and run on your Python are taken. Offline, nothing happens until
the next day.

**What updates by itself.** Only a Python environment that is NeoCore's own: `pipx`, `uv tool`, or
the one the install script makes (`~/.neocore/venv`). Anywhere else (a project venv, conda, a
source checkout, an install from another git repository, Hermes's own Python, the Docker image)
NeoCore only tells you an update is out and how to install it.

**When it installs.** Only when your assistant is idle: no reply in progress in any chat (from
your prompt until the reply ends, however long it works without touching memory, for up to 24
hours), and no prompt, reply or memory tool call on this machine for 10 minutes (a memory server
counts its clients' requests). Settings, the selected release and activity are checked again
after downloads, after the daemon stops, and immediately before a repair reinstall. Apply and
recovery both hold the updater lock and the memory sync lock. Then, in a background process:

1. The version you have is kept as a wheel, its hash checked against PyPI's, so going back needs
   no network. If it cannot be kept, nothing is installed.
2. Automatic updates never change `DATA_FORMAT`. A format-changing release produces a notice:
   coordinate every environment that reads the shared memory, then run `neocore update` by
   hand. A manual format change backs the memory up first (`~/.neocore/updates/backups`, the
   `neocore backup` format), and installs nothing if the backup fails. The shared store records
   its highest format; a release whose reader is older than that cannot be installed, even by
   hand. Restore a compatible backup separately if you deliberately need older code.
   An incompatible target is held without starting more background workers until the target
   or the shared store's format changes.
3. The new release is installed, its entry-point scripts must exist, it must load, and a fresh
   MCP server must answer on it. The journal records whether the memory server unit
   (`neocore server init`) was running. That service must restart and pass its health check,
   including when the old release is restored after a failed update.
4. Any failure puts the old version back the same way. A release that failed here is not tried
   again by itself; an installer error is tried again an hour later, three times at most. Old code
   is never put back by itself once a release with a newer memory format may have run on your
   memory: you are told what happened and where the backup is. Only the three newest backups are
   kept.
5. An update cut short (the machine shut down, or its process was stopped) is finished or put
   back by the next run, which also waits until your assistant is idle; `neocore update` does it
   at once. A background run that keeps ending without an outcome is started less and less often,
   and not at all after five; `neocore update status` says so, and `neocore update` tries at once.

A reply is marked by the tool's prompt hook and cleared by its reply hook. A mark left behind (a
reply stopped by closing the window) is cleared by that chat's next reply, or after 24 hours.
Copilot CLI and opencode have no such hooks, and Cursor's reply hook can run after each message
rather than once at the end: these hosts default to notify, as do Cline (its hooks are new)
and an MCP-only host with no observed reliable reply hooks. NeoCore records each host seen
through MCP initialization or hooks in the last **14 days**. Automatic updates default on only when every recently active
host has its own recent whole-reply hook evidence; one host's hooks never opt another one in.
Unknown and MCP-only clients make the effective mode notify. Hook evidence also expires after
14 days even if the host keeps making memory calls. `neocore update status` lists the active
hosts, their signals and why the mode applies. Claude Code, Codex and Gemini CLI register their
whole-reply hooks. `neocore update auto` (also `on` or `auto on`) explicitly opts in even without
those signals: the idle clock still applies, but an unmarked reply may still be running.
Hooks remain fail-open: they do not block a new prompt
while an install is already in progress.

Authenticated REST memory calls also register a client without whole-reply signals; a claimed
host name in the request does not grant those signals. Health monitors do not count as clients.
These observations use the same 14-day window, and explicit `neocore update auto` overrides
the default notify policy.

An environment can serve more than one memory home. The updater includes its own home, the
home configured by its memory service unit, and every home registered by this Python's daemons,
MCP servers, hooks, shared servers and direct store opens. Each registers before serving memory
or recording host activity, including when `NEOCORE_HOME` differs between processes in that
environment. It checks all their settings, pins, failed releases, reply marks and activity;
the longest configured idle interval applies. It takes their update and sync locks in a fixed
order and renews every sync lease during installs and repairs. Their highest format floor
applies even to a manual update or rollback. A manual format change backs up every home first;
the journal records each backup. Manual commands retain their explicit override of the idle
wait, but do not bypass pins, locks or format floors.

These registrations survive package reinstalls, under that Python environment's prefix in
the `neocore-update/served/` directory, independently of `HOME` and `NEOCORE_HOME`. A new service
home waits until an installation finishes; an already
registered service can restart during its health check. An ambiguous service home, unavailable
home or unreadable registration/settings makes updates notify-only, even after explicit auto;
installation waits for that information to be resolved. Check the unit's `--home` and these
records. Remove a retired home's registration only after that environment no longer serves it:
remove its record in `served/` and its entry in `neocore-update/state.json`'s `homes` list while
no update is running.

`neocore-update/state.json` is the installation's shared ledger: release cache, retry counts,
spawn backoff, held targets, rollback history and verified wheel receipts do not reset when a
command comes from another home. Settings and host/activity records remain with each home;
all registered homes must permit an automatic update. Journals and wheel files stay in their
originating homes. Every update and recovery checks all homes for unfinished transactions,
repairs one using its own journal and wheels before selecting an update, and holds the
environment lock plus every home's update and sync locks. Multiple conflicting journals are
kept for manual repair rather than guessing their order. Unreadable registry or ledger state
also postpones installation.
Notices are consumed once per environment, and status includes the environment's recent
outcomes and available verified wheels. Each originating home also keeps its local log.

Open chats keep working: each one's MCP server sees the new version and passes every later request
to a fresh server running it, and tells the chat its tools changed. Your next prompt shows one line
saying what happened, and `~/.neocore/updates/log.jsonl` keeps the record.

```bash
neocore update              # check and install the newest release now
neocore update check        # check now and say what would happen
neocore update status       # version, settings, what is kept for rollback, recent updates
neocore update rollback     # go back to the version the last update replaced
neocore update notify       # only tell me when an update is out
neocore update off          # no checks at all (NEOCORE_NO_UPDATE=1 does the same)
neocore update auto         # explicitly allow updates once idle, including hosts without signals
neocore update pin 0.4.0    # stay on (or move to) one release; `unpin` follows releases again
neocore update idle 30      # wait 30 idle minutes instead of 10
```

A version you roll back from is not installed automatically again; `neocore update` installs the
newest release when you choose. Home settings live in `update-safe.json`; installation failure
history is authoritative in the environment ledger.
`update.json` is a notice-only mirror for old copies. Restrictions found there are imported
conservatively and cannot erase choices in the authoritative file. A fingerprint includes both
content and file identity/time, so an old
`neocore update auto off` is respected even when it rewrites identical JSON. Any external
mirror edit can only tighten settings; an old copy's routine check may also switch the safe
updater to notify. Choose `neocore update auto` through 0.4.x to opt in again. A busy lock defers
the operation; no settings write runs without its lock. `NEOCORE_NO_UPDATE=1` blocks all
installation, recovery, rollback and pin entry points, including explicit commands.
Every safe check and apply re-asserts the mirror, including after a legacy check writes stale
state during the call, and honours a legacy sync lock. A pin permits restoration of the
transaction's recorded previous version if the pinned update fails and your choice has not
changed. New settings, activity and the disable flag are still checked before restoration.

**Upgrading from 0.3.12 through 0.3.15 to 0.4.0.** The step to 0.4.0 is made by the updater of the release you
have, which installs at its daily check without waiting for idle. To avoid that, run
`neocore update auto off` on the old release before its daily check; close your assistants and
run `neocore update` by hand when you are ready. From 0.4.0 on, updates work as described here.
Once a 0.4.x updater shares the memory folder, it always marks old copies notice-only, whatever
its own mode or pin. Run `neocore update` by hand in an old environment to upgrade it. This
cannot retroactively stop an old installer that was already running before the mirror existed.

**Windows.** A running `neocore.exe` cannot be replaced. The Claude Code and Codex plugins start
their memory server as `neocore mcp`. In a pip-less venv made by `uv venv` (including the
0.3.x installer), older updaters could remove another console script before failing on the
locked executable. Before uninstalling, 0.4.x preflights every console launcher and postpones
with bounded backoff and a notice if one is locked. A repair also waits while the executable
is open, keeps its journal, then forces the kept package to reinstall and checks the scripts
after the executable closes. A server entry that starts Python instead
(`neocore mcp-config` prints one) does not hold the file.

Manual `neocore.exe update` and `neocore.exe update rollback` hand their work to the same
environment's Python after the console launcher exits. The command prints its result log
(`updates/manual-*.log`); `neocore update status` shows the outcome. Recovery messages use the
environment's `python -m neocore update` form, which does not hold the console launcher open.

**If an update was cut off.** Run that environment's `python -m neocore update` to finish or
repair it. Pending repairs in every registered home run under the environment, update and sync
locks before any index request;
cached wheels allow it to finish offline. Automatic recovery requires NeoCore to import.
If it cannot, close your assistants
and open the journal in `~/.neocore/updates/pending-*.json`: its `repair_command` reinstalls the
recorded previous version from the exact kept wheel, offline, without importing NeoCore. It
uses the environment's own pip (including pipx environments) or uv; on Windows the command is
PowerShell syntax. Then run `python -m neocore update` again. For a format-changing update,
check the journal's format and backup information before restoring older code.
An owned environment repaired from its journal's verified wheel stays managed, including
after successful recovery removes the journal. Other local `file:` installations remain
notice-only. Recovery rechecks ownership and provenance too; missing package metadata is repairable only in
an owned environment with the journal's verified previous wheel. A local installation outside
those verified receipts is never replaced by recovery. A service restart must answer its HTTP
health endpoint over the configured Unix
socket or TCP port (including the default port); an unready service keeps the repair journal
and is reported as a failure.
TCP checks use the configured `--host` directly, without an HTTP proxy. Wildcard IPv4 and IPv6
binds are checked through their corresponding loopback address.

**Hermes.** The plugin's own copy is updated with Hermes: `hermes plugins update neocore`, then
`hermes gateway restart` when no one is talking to your assistant. When a release is out, Hermes's
log says so; nothing is ever said in a conversation. Hermes reads the same memory as any other
copy on the machine but is never updated by one: when a release says it stores memory
differently, update Hermes too, since an older copy cannot read memory a newer one has converted.

**For maintainers.** A GitHub release marked as a pre-release must carry a pre-release version
(`0.4.0rc1`): it reaches only people who ask for it (`pip install --pre`), so a release can be
tried before everyone gets it. A full release must carry a stable version and appears at the
daily check; automatic installs still obey the idle, format and safety gates
(`scripts/release/check_channel.py` stops the publish otherwise; a manual
run of the publish workflow must be on the release's tag, and the full test matrix runs first).
To stop a bad release, yank it on PyPI: no install takes it, and installs already on it move to
the newest release that is not yanked. Bump `DATA_FORMAT` in `neocore/update.py` (one plain
`DATA_FORMAT = <number>` line: an update reads it from the new wheel without running it) when a
release stores memory in a way older releases cannot read, and convert the memory only once the
update has finished (never while `neocore.update.installing()` is true). The Hermes plugin must
require at least `neocore-memory` 0.4.0: in 0.3.12 to 0.3.15, the update check installs into the
Python that calls it.

## Quick start: Hermes Agent

NeoCore is a memory provider for [Hermes Agent](https://github.com/NousResearch/hermes-agent)
(0.22.2 or newer is required):

```bash
hermes plugins install VincentPorquet777/neocore/integrations/hermes
hermes plugins enable neocore
hermes memory setup          # pick "neocore"
```

Install with the GitHub path above, not `hermes plugins install neocore` from Hermes's plugin
list: the list still points at NeoCore 0.4.4, which fails when enabled. The fix is waiting for
review in [NousResearch/hermes-agent#172061](https://github.com/NousResearch/hermes-agent/pull/172061).

Your own Hermes conversations (the CLI, the desktop app, and your own direct messages) join the
same memory as Claude Code and Codex: this machine's after `neocore setup`, or your memory
server after `neocore connect`. Hermes gets the same memory tools. Groups, and anyone else who
messages your agent, keep a separate memory per chat and never see yours. Settings, what is
stored and the one-time downloads are described in [integrations/hermes](integrations/hermes/README.md).

## Quick start: Gemini CLI, Cursor, Cline, Copilot CLI, opencode

`neocore setup` also sets up each of these it finds on the machine (`--tools gemini-cli,cursor`
to pick, `--tools none` to skip). Each gets what its own hooks allow:

| Tool | Memory tools (MCP) | Recall with every prompt | Turns kept in the memory |
|---|---|---|---|
| Gemini CLI | yes | yes (`BeforeAgent` hook) | yes (`AfterAgent` hook) |
| Cursor (Grok Build) | yes | no: its prompt hook cannot add text, so the agent searches | yes |
| Cline (VS Code extension) | yes | yes (`UserPromptSubmit` hook) | yes (`TaskComplete` hook) |
| GitHub Copilot CLI | yes | no: its prompt hook cannot add text | not yet |
| opencode | yes | not yet | not yet |

Setup merges into each tool's own settings file and keeps a `.neocore-backup` copy;
`neocore uninstall` removes only NeoCore's entries. Gemini CLI runs MCP servers only in folders
you trust. Cline's hooks are script files in `Documents/Cline/Hooks` (`.ps1` on Windows) and
Cline runs one file per event, so setup never replaces a hook file of your own: it stops and
prints the line to add to it instead. The Cline CLI shares the extension's settings and gets the
memory tools; its prompt hook runs detached, with no way to answer, so it cannot add recall.
For any other tool that speaks MCP, `neocore mcp-config` prints the entry to paste.

Grok Build can also get NeoCore as a plugin ([`integrations/grok-build`](integrations/grok-build)):
the same memory tools and kept turns, through `neocore` on your PATH. On a machine where
`neocore setup` already set up Grok Build, the plugin's hooks stay quiet, so each turn is kept
once.

## Quick start: any assistant

```python
from neocore import Memory

memory = Memory("memory.db")   # uses the embedder `neocore setup` downloaded, if present

memory.add(conversation="chat-1", user="I moved to Lisbon in May for the Feedzai job.",
           assistant="Congratulations on the move!", at="2026-05-03T10:00:00Z")
memory.add(conversation="chat-2", user="My card PIN hint is in the blue notebook.",
           scope="private")

result = memory.recall("Where do I work now?", scopes=["internal"])
print(result.rendered)   # dated, verbatim, budgeted block for your prompt
print(result.receipt)    # every delivered excerpt: evidence id + character offsets
```

- `memory.revoke(evidence_id, reason=...)` hides a message until `memory.store.restore(...)`.
- `memory.forget(evidence_id, reason=...)` deletes the text and keeps an audit tombstone.
- `memory.abandon_branch(branch_id, reason=...)` drops an edited-away branch.
- `memory.form_facts(ask)` forms dated facts with any model: `neocore.llm` has Hermes CLI, Codex
  CLI, Claude CLI and OpenAI-compatible backends. Without an `llm` setting it uses the first one
  installed, in that order: Hermes on the model you set up there, then Codex or Claude Code on
  your own sign-in.

The only required dependency is the Python standard library. `pip install neocore-memory[embed]`
adds dense recall (numpy, onnxruntime, tokenizers).

## How it works

```
 your prompt ──► hook ──► warm daemon ──► Governed Recall ──► (optional filter) ──► context
                                          │  permitted?  scope · revoked · branch · revision
                                          │  rank        BM25 + bge-small, reciprocal-rank fused
                                          │  render      verbatim, dated, budgeted, receipts
 finished reply ──► sync ──► store (SQLite: immutable messages + access log)
                      └──► background, your own Codex/Claude sign-in:
                           facts (dated, cite their messages) · sleep (newest wins) · lessons
```

- **Store** (`neocore/store.py`): one immutable row per message. An append-only access log
  covers revoke, restore and forget, and a branch log covers abandoned branches. Nothing is ever
  updated in place.
- **Recall** (`neocore/recall.py`): permission is decided first. Ranking only ever sees permitted
  messages, so a forbidden message cannot "rank its way in".
- **Formation, sleep, lessons** (`neocore/assistant/`): facts are add-only and cite their
  sources. Sleep judges groups of near-duplicate facts (current, history, superseded, outdated,
  duplicate) and every verdict can be undone. Lessons cite the facts they draw on.

More in [docs/how-it-works.md](docs/how-it-works.md) and [docs/governance.md](docs/governance.md).

## Evals

Everything below runs through `neocore.Memory` and `GovernedRecall` from this repository. The
recall step makes no model calls. Reader and judge are the only models. See
[evals/README.md](evals/README.md) to reproduce them. The method and these results are written up
in the [NeoCore paper](https://doi.org/10.5281/zenodo.25062251) on Zenodo.

| Benchmark | Questions | NeoCore | Reader / judge | Recall p50 | Cost |
| --- | --- | --- | --- | --- | --- |
| LoCoMo (10 conversations, categories 1–4) | 1,540 | **87.5%** | gpt-4.1-mini / gpt-4o-mini | 16 ms | $2.42 |
| LongMemEval-S | 500 | **89.6%** | gpt-4.1-mini / gpt-4o (official prompts) | 20 ms | $1.52 |
| Governance (leaks) | 1,540 | **0** (control: 1,540) | none | 14 ms | $0 |

Recall speed on LoCoMo has its own free check, no API key needed: `python evals/recall_speed.py`
times all 1,540 recalls, the embedding of the question included, and checks every receipt for
model calls. On 0.4.7, on a desktop CPU (Intel i9-12900K, Python 3.14): p50 15.4 ms, p95 19.5 ms,
worst 27.5 ms, 0 model calls.

By category:

| LoCoMo | | LongMemEval-S | |
| --- | --- | --- | --- |
| single-hop (841) | 91.8% | single-session-user (70) | 98.6% |
| temporal (321) | 88.2% | knowledge-update (78) | 92.3% |
| multi-hop (282) | 82.3% | temporal-reasoning (133) | 91.7% |
| open-domain (96) | 63.5% | single-session-preference (30) | 90.0% |
| | | single-session-assistant (56) | 87.5% |
| | | abstention (30, overlaps the others) | 86.7% |
| | | multi-session (133) | 82.0% |

Recall makes no model calls in every row. The cost is the reader and judge calls through
OpenRouter.

Caveats, stated plainly:

- **Tuned on these benchmarks.** Recall settings (budget, top-k, the 30% fact share) were tuned
  on a stratified pilot of LongMemEval-S and four LoCoMo conversations, so these are not fully
  held-out numbers.
- **Facts formed once.** Facts were formed once per session with gpt-4o-mini and are reused here
  (`evals/data/*facts*`).
- **Lenient LoCoMo judge.** Our LoCoMo judge prompt is generous about wording, like the Mem0
  protocol, but it is our own prompt.
- **Others' headline figures use bigger models.** Zep's 94.7% on LoCoMo uses gpt-5.4 to answer
  and to judge; Mem0's 94.4% (LongMemEval) and 92.5% (LoCoMo) do not state their answering model or
  judge. With the same small answering model as ours, published LoCoMo results range from 64% to
  93%, and some systems score above NeoCore. We have not re-run them. The like-for-like comparison,
  with sources, is in [Where NeoCore stands](https://aiforge.uk/blog/where-neocore-stands/).

## Status and limits

NeoCore 0.3 is beta.

- **Battle-tested scale is modest.** The assistant integration has run daily on one developer's
  Claude Code and Codex history (thousands of turns), and the engine has run behind three
  production assistants. Scale tests on large corpora are still to come.
- **NeoSift runs on a graphics card** (NVIDIA or Apple silicon). Other machines use the hosted
  scorer or unfiltered recall.
- **NeoSift reads English.** Prompts in other languages get unfiltered recall; memories in
  other languages need `neocore embedder multilingual`. Word matching does not split Chinese
  or Japanese into words, so recall there rests on the embedder alone.
- **NeoSift has learned mostly from one developer's coding prompts so far.** On two business
  assistants' prompts it agreed with its teacher less well (0.68 against 0.80, an earlier
  round). Opt-in sharing is how it learns everyone's.
- **Windows, macOS and Linux.** The daemon and hooks are developed on Windows and use only the
  standard library elsewhere. Please report issues.
- **Gemini CLI, Cursor, Copilot CLI and opencode are new (0.3.6).** Gemini CLI, Copilot CLI and
  opencode were each checked to load NeoCore's memory tools from what setup writes. Cursor (now
  also called Grok Build) was checked live on Windows: its hooks kept a chat, and a fresh chat
  found it with `neocore_search`. The hooks are tested with the inputs each tool documents.
  Long daily use so far is on Claude Code, Codex and Hermes.
- **Cline is new (0.4.5).** Its hooks were built from Cline 4.1's source, tested with the inputs
  it sends, and run on Windows the way Cline runs them (PowerShell, the real hook files, text in
  French, Japanese and emoji). They have not yet been checked inside a live Cline chat.

## Cite

The paper is on Zenodo: [doi.org/10.5281/zenodo.25062251](https://doi.org/10.5281/zenodo.25062251)
(that DOI always opens the newest version; v2 of 19 Dec 2026 is
[10.5281/zenodo.25426422](https://doi.org/10.5281/zenodo.25426422)).

```bibtex
@misc{porquet2026neocore,
  author    = {Porquet, Vincent},
  title     = {NeoCore: Zero-Model-Call, Governed Recall for a Long-Term Memory Shared Across AI Coding Agents},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25062251},
  url       = {https://doi.org/10.5281/zenodo.25062251}
}
```

## License

Apache-2.0. See [LICENSE](LICENSE).
