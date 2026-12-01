# Using SED_Tools with AI assistants

AI assistants (Claude, ChatGPT, Codex, Copilot, Cursor and others) are often
asked for synthetic magnitudes, a filter curve or a model spectrum. Left to
themselves, they write the integral, the unit conversions and the zero points
again, and these hand-written versions differ from the published ones in ways
that are hard to see: the wrong detector weighting alone shifts Gaia G by
about 0.035 mag ([Filters](filters.md)). SED_Tools gives assistants three
ways to use its own, tested, code instead:

1. **The MCP server**, `sed-tools-mcp`: tools that an assistant calls
   directly, with JSON results whose units are stated;
2. **The skill**, `skills/sed-tools/SKILL.md`: instructions that tell Claude
   when to reach for SED_Tools and which call answers which task;
3. **The files** `AGENTS.md`, `CLAUDE.md` and `docs/llms.txt`: what a coding
   agent reads in this repository, and an index of these pages.

## The MCP server

The [Model Context Protocol](https://modelcontextprotocol.io) (MCP) is the
standard by which an assistant starts a local program and calls the tools it
offers. The server is an optional extra, so the core install is unchanged:

```bash
pip install "sed-tools[mcp]"
```

This adds the command `sed-tools-mcp`, which serves the tools over stdio (the
assistant starts it as a child process and talks to it through its standard
input and output). It needs no options and uses the configured data directory
(`sed-tools config`).

It offers seven tools. Each returns JSON, with the units of its numbers stated
in the result and NaN or infinite values as `null`:

| Tool | Arguments | Returns |
|---|---|---|
| `search_filters` | `text`, `facility`, `instrument`, `band`, `wavelength` (Å, one value or a range), `pivot` and `fwhm` (Å ranges), `detector_type`, `limit` | The matching bands and their properties (pivot, FWHM, zero points, detector type), and the total number of matches |
| `fetch_filter_set` | `facility`, `instrument` | The installed folder, its bands and its MESA `instrument` line |
| `list_grids` | `source` (`"local"`, the default, or `"njm"`, `"svo"`, `"msg"`, `"mast"`, `"all"`), Teff, log g and [M/H] ranges (applied to installed grids; a remote source states none) | Each grid's name and source, and for an installed grid its parameter and wavelength ranges |
| `fetch_grid` | `name` (from `list_grids` with a remote source), `source`, Teff, log g and [M/H] ranges (applied by NJM and MSG; SVO grids are downloaded whole) | The installed folder, the source used, the number of spectra and their parameter ranges, the size on disk (MB) and the MESA `stellar_atm` line(s) |
| `synthetic_photometry` | `grid`, `stars` (one object per star, as `photometry_table` reads a row), `filters`, `systems` | One row per star with a magnitude per band and system, `<band>_<system>` ([Pipelines](pipelines.md)) |
| `get_spectrum` | `grid`, `teff`, `logg`, `metallicity`, `extra_axes`, `wavelength_min`, `wavelength_max` | The wavelengths (Å) and surface f_λ (erg/s/cm²/Å), and the parameters used |
| `mesa_inlist` | `name`: a grid, `"Facility/Instrument"` or a folder | The `stellar_atm` or `instrument` line(s) for the `&colors` inlist |

`synthetic_photometry` and `get_spectrum` use installed grids, which
`list_grids` lists. `fetch_grid` installs one; as a whole grid can hold
thousands of spectra and several GB, it should be given the ranges the task
needs, and it reports the size it downloaded ([Spectral grids](grids.md)).
Hence, a session typically runs `list_grids` (and, for a grid not yet
installed, `fetch_grid`), then `search_filters` and `fetch_filter_set`, then
`synthetic_photometry`.

### Adding it to an assistant

**Claude Code** (`--scope user` makes it available in every project;
without it, only in the current one):

```bash
claude mcp add --scope user sed-tools -- sed-tools-mcp
```

`claude mcp list`, or `/mcp` inside Claude Code, shows whether it is
connected.

**Claude Desktop:** add the server to `claude_desktop_config.json` (Settings,
Developer, Edit Config; on macOS the file is
`~/Library/Application Support/Claude/claude_desktop_config.json`), then
restart the application:

```json
{
  "mcpServers": {
    "sed-tools": {"command": "sed-tools-mcp"}
  }
}
```

A desktop application does not see the `PATH` of a shell or a virtual
environment. Hence, if SED_Tools is installed in one, the command is given as
the absolute path that `which sed-tools-mcp` prints. A data directory other
than the configured one is set in the server's environment:

```json
{
  "mcpServers": {
    "sed-tools": {
      "command": "/home/you/venvs/astro/bin/sed-tools-mcp",
      "env": {"SED_DATA_DIR": "/data/sed_tools"}
    }
  }
}
```

The server's messages (a download's progress) go to its standard error, which
Claude Desktop writes to `mcp-server-sed-tools.log` (on macOS in
`~/Library/Logs/Claude/`).

**Codex** (the CLI and the IDE extension; OpenAI's Codex documentation says
the ChatGPT desktop app shares this configuration):

```bash
codex mcp add sed-tools -- sed-tools-mcp
```

or, in `~/.codex/config.toml`:

```toml
[mcp_servers.sed-tools]
command = "sed-tools-mcp"
```

Other clients that start local stdio servers (Cursor, VS Code and others)
take the same command. We note that ChatGPT on the web connects only to
remote MCP servers; a local server reaches it through OpenAI's Secure MCP
Tunnel, which OpenAI's documentation describes.

## The skill

A skill is a folder with a `SKILL.md` file: a name and a description, which
Claude reads at the start of every conversation, and instructions, which it
reads only when a task matches the description
([Anthropic's documentation](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)).
The SED_Tools skill is in this repository at
[`skills/sed-tools/SKILL.md`](https://github.com/nialljmiller/SED_Tools/blob/main/skills/sed-tools/SKILL.md).
Its description makes Claude use SED_Tools whenever a task needs synthetic
photometry, filter curves, stellar spectra or MESA colours, and its
instructions list the call for each task and the conventions (units, zero
points, detector weighting, surface flux) that must not be re-derived.

Claude Code finds skills only in `~/.claude/skills/` (every project) and in a
project's `.claude/skills/`. Hence, the folder is copied there from a clone:

```bash
git clone https://github.com/nialljmiller/SED_Tools.git
mkdir -p ~/.claude/skills
cp -r SED_Tools/skills/sed-tools ~/.claude/skills/
```

For claude.ai, the folder is zipped and the zip file uploaded in claude.ai's
settings, where custom skills are added (code execution must be enabled):

```bash
cd SED_Tools/skills && zip -r sed-tools.zip sed-tools
```

The skill tells Claude to install and run SED_Tools. It therefore helps only
where Claude can install a Python package and reach the data: in Claude Code
on your own machine, and in claude.ai where the code-execution sandbox has
network access. Through the Claude API, skills run in a container without
network access or package installation, where SED_Tools cannot be installed.

## The files

| File | For | What it holds |
|---|---|---|
| [`AGENTS.md`](https://github.com/nialljmiller/SED_Tools/blob/main/AGENTS.md) | Coding agents working in this repository (Codex, Cursor, Copilot and others read it) | Where to start when using SED_Tools; the layout, tests and rules for changing it |
| [`CLAUDE.md`](https://github.com/nialljmiller/SED_Tools/blob/main/CLAUDE.md) | Claude Code in this repository | `AGENTS.md`, imported, and where the skill and the server are |
| [`docs/llms.txt`](https://github.com/nialljmiller/SED_Tools/blob/main/docs/llms.txt) | Any assistant reading the documentation | An index of these pages in the [llms.txt](https://llmstxt.org) format, with links to their Markdown |

An assistant without the server or the skill can be pointed at the raw
`llms.txt`:

```text
https://raw.githubusercontent.com/nialljmiller/SED_Tools/main/docs/llms.txt
```
