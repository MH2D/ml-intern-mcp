# ml-intern-mcp

Use [HuggingFace ml-intern](https://github.com/huggingface/ml-intern) tools from Claude Code — without running ml-intern's own agent.

## What this is

ml-intern is an autonomous ML research agent by HuggingFace. It has two things:
1. **A brain** — an LLM loop with a system prompt that knows ML workflows
2. **Hands** — tools for the HF ecosystem (dataset inspection, paper search, docs, Hub operations, compute jobs)

This project extracts the **hands** and gives them to Claude Code. Claude's model does the reasoning; ml-intern's tools provide HF-specific capabilities.

## Comparison

| | ml-intern | ml-intern-mcp + Claude Code |
|---|---|---|
| **LLM** | Uses its own (Anthropic/OpenAI key required) | Uses Claude Code's model (no extra key) |
| **Tools** | 15+ tools (HF + GitHub + sandbox + web) | 8 HF-specific tools (Claude Code already has the rest) |
| **Agent brain** | Built-in system prompt | Skills in `.claude/skills/` replicate the same workflows |
| **Runs as** | Standalone CLI or web app | MCP server piped through Claude Code |
| **Auth** | HF_TOKEN + LLM API key | HF_TOKEN only |

### Tools exposed (8)

| Tool | What it does |
|---|---|
| `hf_inspect_dataset` | Dataset validation, schema, sample rows |
| `hf_papers` | Paper discovery — trending, search, read, citations, resources (HF + arXiv + Semantic Scholar) |
| `explore_hf_docs` | Browse/search 37 HF library doc endpoints |
| `fetch_hf_docs` | Fetch full markdown from HF doc pages |
| `hf_repo_files` | List/read/upload/delete files on HF Hub |
| `hf_repo_git` | Branches, tags, PRs, repo creation |
| `hf_jobs` | Launch/monitor compute jobs (Python or Docker, CPU to H100x8) |
| `find_hf_api` | Search HF REST API endpoints with curl examples |

### Tools NOT included (Claude Code already has equivalents)

`web_search`, `github_read_file`, `github_find_examples`, `github_list_repos`, `research` (sub-agent — replaced by skills)

## Setup

### 1. Clone

```bash
git clone <this-repo> ml-intern-mcp
cd ml-intern-mcp
git clone https://github.com/huggingface/ml-intern.git
```

### 2. Configure token

Get a HuggingFace access token:

1. Go to [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
2. Click **Create new token**
3. Select **Write** role (needed for repo uploads, job submission, and gated dataset access — Read works for read-only tools)
4. Copy the token (starts with `hf_...`)

```bash
cp .env.example .env
# Edit .env and paste your token
```

```
HF_TOKEN=hf_your_token_here
```

### 3. Install dependencies

```bash
uv sync
```

### 4. Register with Claude Code

Add to your project's `.mcp.json` (or any project where you want the tools):

```json
{
  "mcpServers": {
    "ml-intern-mcp": {
      "type": "stdio",
      "command": "uv",
      "args": ["run", "--directory", "/path/to/ml-intern-mcp", "python", "server.py"]
    }
  }
}
```

Or register globally in `~/.claude/settings.json` under `enableAllProjectMcpServers` to make it available everywhere.

Restart Claude Code. It will prompt you to approve the MCP server.

### 5. Verify

Run `/mcp` in Claude Code — you should see `ml-intern-mcp` with 8 tools listed.

## Skills (optional)

The MCP server gives Claude Code the tools but not the ML workflow knowledge. The `skills/` directory contains prompt files that replicate ml-intern's "brain":

| Skill | Purpose |
|---|---|
| `/ml-intern` | **Master prompt** — full ml-intern system prompt: research-first workflow, error prevention, HF patterns |
| `/ml-research` | Deep literature crawl: papers → citation graphs → methodology sections → training recipes |
| `/ml-train` | End-to-end training: research → validate dataset → write script → pre-flight check → submit job |
| `/ml-inspect-dataset` | Dataset audit with training format validation (SFT/DPO/GRPO) |
| `/ml-papers` | Paper discovery workflows: search, read, cite, recommend, find resources |
| `/ml-docs` | HF documentation search across 37 library endpoints |
| `/ml-repo` | HF repository management: files + git operations |
| `/ml-jobs` | Compute job management: hardware sizing, timeouts, monitoring, OOM recovery |
| `/ml-autonomous` | Continuous iteration loop: research → train → evaluate → improve, never stop |

To use them, copy the `skills/` directory to `.claude/skills/` in any project where you want them available. Then invoke with slash commands in Claude Code (e.g., `/ml-train`).

## Updating ml-intern

The `ml-intern/` directory is a plain git clone — no modifications. To pull updates:

```bash
cd ml-intern && git pull
```

## How it works

`server.py` imports handler functions directly from ml-intern's tool modules and wraps each one as a [FastMCP](https://github.com/jlowin/fastmcp) tool. A minimal session object provides `HF_TOKEN` to handlers that need authentication. The server runs over stdio — Claude Code pipes JSON-RPC through it.

```
Claude Code  ←→  (stdio JSON-RPC)  ←→  server.py  →  ml-intern handler functions
```

No code in `ml-intern/` is modified. The full ml-intern dependency tree is installed (includes litellm, pymongo, etc.) because the import chains are deep, but only the tool handlers are used at runtime.
