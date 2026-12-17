# Using SED_Tools with AI assistants

These files make artificial-intelligence (AI) assistants (Claude, ChatGPT, Codex, Copilot, Cursor and
others) call SED_Tools' tested code for synthetic magnitudes, filter curves
and model spectra instead of writing the integral, unit conversions and zero
points again.

| File | For | What it holds |
|---|---|---|
| [`skills/sed-tools/SKILL.md`](https://github.com/nialljmiller/SED_Tools/blob/main/skills/sed-tools/SKILL.md) | Claude | The SED_Tools skill: when to use SED_Tools, the call for each task and the conventions that must not be re-derived (units, zero points, detector weighting, surface flux) |
| [`AGENTS.md`](https://github.com/nialljmiller/SED_Tools/blob/main/AGENTS.md) | Coding agents working in this repository (Codex, Cursor, Copilot and others read it) | Where to start when using SED_Tools, and the layout, tests and rules for changing it |
| [`CLAUDE.md`](https://github.com/nialljmiller/SED_Tools/blob/main/CLAUDE.md) | Claude Code in this repository | `AGENTS.md`, imported, and where the skill is |
| [`docs/llms.txt`](https://github.com/nialljmiller/SED_Tools/blob/main/docs/llms.txt) | Any assistant reading the documentation | An index of these pages in the [llms.txt](https://llmstxt.org) format, with links to their Markdown; raw at `https://raw.githubusercontent.com/nialljmiller/SED_Tools/main/docs/llms.txt` |

## The skill

- A skill is a folder with a `SKILL.md` file: a name and a description, which
  Claude reads at the start of every conversation, and instructions, which it
  reads only when a task matches the description
  ([Anthropic's documentation](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)).
  The SED_Tools description covers tasks that need synthetic photometry,
  filter curves, stellar spectra or MESA colours.
- Claude Code finds skills only in `~/.claude/skills/` (every project) and in
  a project's `.claude/skills/`, so the folder `skills/sed-tools` of a clone
  is copied (`cp -r`) or linked there.
- claude.ai takes the folder as a zip file (`zip -r sed-tools.zip sed-tools`),
  uploaded in its settings where custom skills are added; code execution must
  be enabled.
- The skill installs and runs SED_Tools 0.7.0 or newer, so it works only
  where Claude can install a Python package and reach the data: Claude Code on
  a local machine, and claude.ai where the code-execution sandbox has network
  access. Through the Claude API, skills run in a container without network
  access or package installation, where SED_Tools cannot be installed.
