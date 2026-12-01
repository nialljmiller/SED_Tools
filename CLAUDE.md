@AGENTS.md

## Claude Code

- The SED_Tools skill is [`skills/sed-tools/SKILL.md`](skills/sed-tools/SKILL.md).
  Claude Code finds skills only under `.claude/skills/` or
  `~/.claude/skills/`, so copy or link the folder there to use it in other
  projects ([docs/ai-assistants.md](docs/ai-assistants.md) gives the steps).
- `sed-tools-mcp` (from `pip install "sed-tools[mcp]"`) is added with
  `claude mcp add --scope user sed-tools -- sed-tools-mcp`.
