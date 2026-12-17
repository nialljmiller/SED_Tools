# Using SED_Tools with AI assistants

Files that point artificial-intelligence (AI) assistants at SED_Tools:

- [`skills/sed-tools/SKILL.md`](https://github.com/nialljmiller/SED_Tools/blob/main/skills/sed-tools/SKILL.md):
  the Claude skill (when to use SED_Tools, the call for each task, the
  conventions);
- [`AGENTS.md`](https://github.com/nialljmiller/SED_Tools/blob/main/AGENTS.md):
  for coding agents in this repository (Codex, Cursor, Copilot and others);
- [`CLAUDE.md`](https://github.com/nialljmiller/SED_Tools/blob/main/CLAUDE.md):
  imports `AGENTS.md` for Claude Code;
- [`docs/llms.txt`](https://github.com/nialljmiller/SED_Tools/blob/main/docs/llms.txt):
  an index of these pages in the [llms.txt](https://llmstxt.org) format; raw at
  `https://raw.githubusercontent.com/nialljmiller/SED_Tools/main/docs/llms.txt`.

## The skill

- Claude Code: copy or link (`cp -r`) `skills/sed-tools` into
  `~/.claude/skills/` or a project's `.claude/skills/`.
- claude.ai: upload `zip -r sed-tools.zip sed-tools` where custom skills are
  added in settings, with code execution enabled.
- The skill installs SED_Tools 0.7.0 or newer, so it needs package installs
  and network access: not available to skills run through the Claude
  application programming interface (API).
