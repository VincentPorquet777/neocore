# NeoCore for Grok Build

One local memory for every AI you use. What you tell Claude Code, Codex, Gemini CLI or Hermes,
Grok Build can find, and what you do in Grok Build they can find too.

- **Memory tools.** `neocore_search`, `neocore_open`, `neocore_facts`, `neocore_chats` and
  `neocore_timeline` search your past chats and settled facts, with dates and the AI each came
  from. Search runs on your machine and makes no model calls.
- **Every finished turn kept.** After each reply, the turn joins your memory, so later chats in
  any of your AIs can find it.

Grok Build's prompt hook cannot add text to a prompt, so recall here is the agent calling
`neocore_search`, not memory added to every prompt as in Claude Code.

## Install

NeoCore itself is a Python package. Install it once, then add this plugin:

```bash
pipx install "neocore-memory[embed]" && neocore setup
```

The plugin runs `neocore`, so it must be on your PATH, and it needs NeoCore 0.4.7 or later
(`pipx upgrade neocore-memory` updates an older install). If `neocore setup` already set up
Grok Build (Cursor) on this machine, the plugin's hooks stay quiet and each turn is kept once.

Everything stays on your machine unless you connect it to your own memory server with
`neocore connect`. See the [main README](https://github.com/VincentPorquet777/neocore) for
privacy, limits and how recall works.
