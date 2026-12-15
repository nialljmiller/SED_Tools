# Using SED_Tools with AI assistants

This page shows how to make AI assistants (Claude, ChatGPT, Codex, Copilot,
Cursor and others) use SED_Tools' own tested code when asked for synthetic
magnitudes, a filter curve or a model spectrum. Left to themselves, they write
the integral, the unit conversions and the zero points again, and their
versions differ from the published ones in ways that are hard to see. The
wrong detector weighting alone shifts Gaia G by about 0.1 mag for a Sun-like
star ([Filters](filters.md)).

The SED_Tools ‘skill’ tells Claude when to reach for SED_Tools and which call
answers which task, and for Claude Code it is one folder copied into
`~/.claude/skills/` (below). Coding agents read `AGENTS.md` and `CLAUDE.md` in
this repository, and `docs/llms.txt` indexes these pages.

## The skill

A skill is a folder with a `SKILL.md` file. The file holds a name and a
description, which Claude reads at the start of every conversation, and
instructions, which it reads only when a task matches the description
([Anthropic's documentation](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)).

The SED_Tools skill is at
[`skills/sed-tools/SKILL.md`](https://github.com/nialljmiller/SED_Tools/blob/main/skills/sed-tools/SKILL.md).
Its description makes Claude use SED_Tools whenever a task needs synthetic
photometry, filter curves, stellar spectra or MESA colours. Its instructions
list the call for each task and the conventions that must not be re-derived
(units, zero points, detector weighting and surface flux).

Claude Code finds skills only in `~/.claude/skills/` (every project) and in a
project's `.claude/skills/`. Copy the folder there from a clone:

```bash
git clone https://github.com/nialljmiller/SED_Tools.git
mkdir -p ~/.claude/skills
cp -r SED_Tools/skills/sed-tools ~/.claude/skills/
```

For claude.ai, zip the folder and upload the zip file in claude.ai's
settings, where custom skills are added. Code execution must be enabled.

```bash
cd SED_Tools/skills && zip -r sed-tools.zip sed-tools
```

The skill tells Claude to install and run SED_Tools 0.7.0 or newer, so it
only helps where Claude can install a Python package and reach the data.
That is Claude Code on your own machine, and claude.ai where the code-execution sandbox has
network access. Through the Claude API, skills run in a container without
network access or package installation, where SED_Tools cannot be installed.

## The files

| File | For | What it holds |
|---|---|---|
| [`AGENTS.md`](https://github.com/nialljmiller/SED_Tools/blob/main/AGENTS.md) | Coding agents working in this repository (Codex, Cursor, Copilot and others read it) | Where to start when using SED_Tools, and the layout, tests and rules for changing it |
| [`CLAUDE.md`](https://github.com/nialljmiller/SED_Tools/blob/main/CLAUDE.md) | Claude Code in this repository | `AGENTS.md`, imported, and where the skill is |
| [`docs/llms.txt`](https://github.com/nialljmiller/SED_Tools/blob/main/docs/llms.txt) | Any assistant reading the documentation | An index of these pages in the [llms.txt](https://llmstxt.org) format, with links to their Markdown |

An assistant without the skill can be pointed at the raw `llms.txt`:

```text
https://raw.githubusercontent.com/nialljmiller/SED_Tools/main/docs/llms.txt
```
