"""
ml-intern MCP Server — Exposes HuggingFace ML tools for Claude Code.

Wraps tool handlers from huggingface/ml-intern and serves them via
the MCP protocol (stdio transport).
"""

import logging
import os
import sys

from dotenv import load_dotenv

load_dotenv()

# Logging to stderr (stdout is reserved for MCP JSON-RPC protocol)
logging.basicConfig(
    level=logging.INFO,
    format="%(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("ml-intern-mcp")

from fastmcp import FastMCP

# ---------------------------------------------------------------------------
# Minimal session mock — handlers use session.hf_token; hf_jobs also
# references sandbox/send_event but degrades gracefully with our stubs.
# ---------------------------------------------------------------------------


class _MinimalSession:
    def __init__(self):
        self.hf_token: str | None = os.environ.get("HF_TOKEN")
        self.sandbox = None
        self._running_job_ids: set[str] = set()

    async def send_event(self, event):
        logger.info("Event: %s", event.event_type)


_session = _MinimalSession()


# ---------------------------------------------------------------------------
# Import handlers from ml-intern
# ---------------------------------------------------------------------------

from agent.tools.dataset_tools import hf_inspect_dataset_handler
from agent.tools.docs_tools import (
    explore_hf_docs_handler,
    hf_docs_fetch_handler,
    search_openapi_handler,
)
from agent.tools.hf_repo_files_tool import hf_repo_files_handler
from agent.tools.hf_repo_git_tool import hf_repo_git_handler
from agent.tools.jobs_tool import hf_jobs_handler
from agent.tools.papers_tool import hf_papers_handler

# ---------------------------------------------------------------------------
# MCP Server
# ---------------------------------------------------------------------------

mcp = FastMCP(
    "ml-intern-mcp",
    instructions=(
        "HuggingFace ML tools: inspect datasets, search papers, browse docs, "
        "manage repos, and run compute jobs on HF infrastructure."
    ),
)


def _compact(d: dict) -> dict:
    """Strip None values from a dict before passing to handlers."""
    return {k: v for k, v in d.items() if v is not None}


# ---------------------------------------------------------------------------
# Tool 1: hf_inspect_dataset
# ---------------------------------------------------------------------------


@mcp.tool(
    name="hf_inspect_dataset",
    description=(
        "Inspect a HuggingFace dataset: status, configs/splits, schema, sample "
        "rows, parquet info. Use to validate dataset format before training or "
        "to understand column names and data types. Supports private/gated "
        "datasets when HF_TOKEN is set."
    ),
)
async def hf_inspect_dataset(
    dataset: str,
    config: str | None = None,
    split: str | None = None,
    sample_rows: int = 3,
) -> str:
    """Inspect a HF dataset.

    Args:
        dataset: Dataset ID in 'org/name' format (e.g. 'stanfordnlp/imdb').
        config: Config/subset name. Auto-detected if not specified.
        split: Split for sample rows. Auto-detected if not specified.
        sample_rows: Number of sample rows to show (default 3, max 10).
    """
    args = _compact(
        {
            "dataset": dataset,
            "config": config,
            "split": split,
            "sample_rows": sample_rows,
        }
    )
    try:
        output, _ = await hf_inspect_dataset_handler(args, session=_session)
        return output
    except Exception as e:
        return f"Error inspecting dataset: {e}"


# ---------------------------------------------------------------------------
# Tool 2: hf_papers
# ---------------------------------------------------------------------------


@mcp.tool(
    name="hf_papers",
    description=(
        "Discover ML research papers, analyze citations, search paper contents, "
        "and find linked resources. Combines HuggingFace Hub, arXiv, and "
        "Semantic Scholar.\n\n"
        "Operations: trending, search, paper_details, read_paper, citation_graph, "
        "snippet_search, recommend, find_datasets, find_models, find_collections, "
        "find_all_resources.\n\n"
        "Typical flows:\n"
        "  search -> read_paper -> find_all_resources -> hf_inspect_dataset\n"
        "  search -> paper_details -> citation_graph (trace influence)\n"
        "  snippet_search -> paper_details -> read_paper (find specific claims)"
    ),
)
async def hf_papers(
    operation: str,
    query: str | None = None,
    arxiv_id: str | None = None,
    section: str | None = None,
    direction: str | None = None,
    date: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    categories: str | None = None,
    min_citations: int | None = None,
    sort_by: str | None = None,
    positive_ids: str | None = None,
    negative_ids: str | None = None,
    sort: str | None = None,
    limit: int | None = None,
) -> str:
    """Search and analyze ML papers.

    Args:
        operation: One of: trending, search, paper_details, read_paper, citation_graph, snippet_search, recommend, find_datasets, find_models, find_collections, find_all_resources.
        query: Search query. Required for search/snippet_search; optional for trending.
        arxiv_id: ArXiv ID (e.g. '2305.18290'). Required for paper_details/read_paper/citation_graph/find_*.
        section: Section name or number for read_paper (e.g. '3', 'Experiments').
        direction: 'citations', 'references', or 'both' for citation_graph.
        date: Date (YYYY-MM-DD) for trending.
        date_from: Start date filter (triggers Semantic Scholar search).
        date_to: End date filter (triggers Semantic Scholar search).
        categories: Field of study filter (e.g. 'Computer Science').
        min_citations: Minimum citation count filter.
        sort_by: 'relevance', 'citationCount', or 'publicationDate'.
        positive_ids: Comma-separated arxiv IDs for recommend.
        negative_ids: Comma-separated negative example IDs for recommend.
        sort: 'downloads', 'likes', or 'trending' for find_datasets/find_models.
        limit: Max results (default 10, max 50).
    """
    args = _compact(
        {
            "operation": operation,
            "query": query,
            "arxiv_id": arxiv_id,
            "section": section,
            "direction": direction,
            "date": date,
            "date_from": date_from,
            "date_to": date_to,
            "categories": categories,
            "min_citations": min_citations,
            "sort_by": sort_by,
            "positive_ids": positive_ids,
            "negative_ids": negative_ids,
            "sort": sort,
            "limit": limit,
        }
    )
    try:
        output, _ = await hf_papers_handler(args)
        return output
    except Exception as e:
        return f"Error in hf_papers: {e}"


# ---------------------------------------------------------------------------
# Tool 3: explore_hf_docs
# ---------------------------------------------------------------------------


@mcp.tool(
    name="explore_hf_docs",
    description=(
        "Browse HuggingFace documentation structure with 200-char previews. "
        "Use to find relevant docs, then call fetch_hf_docs to get full content.\n\n"
        "Pattern: explore_hf_docs (find pages) -> fetch_hf_docs (read full page)."
    ),
)
async def explore_hf_docs(
    endpoint: str,
    query: str | None = None,
    max_results: int = 20,
) -> str:
    """Browse HF documentation.

    Args:
        endpoint: Documentation endpoint. One of: hub, transformers, diffusers, datasets, gradio, trackio, smolagents, huggingface_hub, huggingface.js, transformers.js, inference-providers, inference-endpoints, peft, accelerate, optimum, tokenizers, courses, evaluate, tasks, dataset-viewer, trl, simulate, sagemaker, timm, safetensors, tgi, setfit, lerobot, autotrain, tei, bitsandbytes, sentence_transformers, chat-ui, leaderboards, lighteval, argilla, distilabel, microsoft-azure, kernels, google-cloud.
        query: Optional keyword search to rank/filter pages.
        max_results: Max results (default 20, max 50).
    """
    args = _compact({"endpoint": endpoint, "query": query, "max_results": max_results})
    try:
        output, _ = await explore_hf_docs_handler(args, session=_session)
        return output
    except Exception as e:
        return f"Error exploring docs: {e}"


# ---------------------------------------------------------------------------
# Tool 4: fetch_hf_docs
# ---------------------------------------------------------------------------


@mcp.tool(
    name="fetch_hf_docs",
    description=(
        "Fetch full markdown content of an HF documentation page. "
        "Use after explore_hf_docs to read the complete page."
    ),
)
async def fetch_hf_docs(url: str) -> str:
    """Fetch an HF documentation page.

    Args:
        url: Full URL from explore_hf_docs results (e.g. 'https://huggingface.co/docs/trl/dpo_trainer').
    """
    try:
        output, _ = await hf_docs_fetch_handler({"url": url}, session=_session)
        return output
    except Exception as e:
        return f"Error fetching docs: {e}"


# ---------------------------------------------------------------------------
# Tool 5: hf_repo_files
# ---------------------------------------------------------------------------


@mcp.tool(
    name="hf_repo_files",
    description=(
        "Read and write files in HF repos (models/datasets/spaces).\n\n"
        "Operations:\n"
        "- list: List files with sizes\n"
        "- read: Read text file content\n"
        "- upload: Upload content to repo (can create PR)\n"
        "- delete: Delete files/folders (supports wildcards)"
    ),
)
async def hf_repo_files(
    operation: str,
    repo_id: str | None = None,
    repo_type: str | None = None,
    revision: str | None = None,
    path: str | None = None,
    content: str | None = None,
    patterns: list[str] | None = None,
    create_pr: bool | None = None,
    commit_message: str | None = None,
) -> str:
    """File operations on HF repos.

    Args:
        operation: 'list', 'read', 'upload', or 'delete'.
        repo_id: Repository ID (e.g. 'username/repo-name').
        repo_type: 'model', 'dataset', or 'space' (default: model).
        revision: Branch/tag/commit (default: main).
        path: File path for read/upload.
        content: File content for upload.
        patterns: Patterns to delete (e.g. ['*.tmp', 'logs/']).
        create_pr: Create PR instead of direct commit.
        commit_message: Custom commit message.
    """
    args = _compact(
        {
            "operation": operation,
            "repo_id": repo_id,
            "repo_type": repo_type,
            "revision": revision,
            "path": path,
            "content": content,
            "patterns": patterns,
            "create_pr": create_pr,
            "commit_message": commit_message,
        }
    )
    try:
        output, _ = await hf_repo_files_handler(args, session=_session)
        return output
    except Exception as e:
        return f"Error with repo files: {e}"


# ---------------------------------------------------------------------------
# Tool 6: hf_repo_git
# ---------------------------------------------------------------------------


@mcp.tool(
    name="hf_repo_git",
    description=(
        "Git-like operations on HF repos: branches, tags, PRs, and repo management.\n\n"
        "Operations: create_branch, delete_branch, list_refs, create_tag, "
        "delete_tag, create_pr, list_prs, get_pr, merge_pr, close_pr, "
        "comment_pr, change_pr_status, create_repo, update_repo."
    ),
)
async def hf_repo_git(
    operation: str,
    repo_id: str | None = None,
    repo_type: str | None = None,
    branch: str | None = None,
    from_rev: str | None = None,
    tag: str | None = None,
    revision: str | None = None,
    tag_message: str | None = None,
    title: str | None = None,
    description: str | None = None,
    pr_num: int | None = None,
    comment: str | None = None,
    status: str | None = None,
    new_status: str | None = None,
    private: bool | None = None,
    gated: str | None = None,
    space_sdk: str | None = None,
) -> str:
    """Git operations on HF repos.

    Args:
        operation: One of: create_branch, delete_branch, list_refs, create_tag, delete_tag, create_pr, list_prs, get_pr, merge_pr, close_pr, comment_pr, change_pr_status, create_repo, update_repo.
        repo_id: Repository ID.
        repo_type: 'model', 'dataset', or 'space'.
        branch: Branch name.
        from_rev: Create branch from this revision.
        tag: Tag name.
        revision: Revision for tag.
        tag_message: Tag description.
        title: PR title.
        description: PR description.
        pr_num: PR number.
        comment: Comment text.
        status: Filter PRs: 'open', 'closed', 'all'.
        new_status: New status: 'open' or 'closed'.
        private: Make repo private.
        gated: 'auto', 'manual', or 'false'.
        space_sdk: 'gradio', 'streamlit', 'docker', or 'static'.
    """
    args = _compact(
        {
            "operation": operation,
            "repo_id": repo_id,
            "repo_type": repo_type,
            "branch": branch,
            "from_rev": from_rev,
            "tag": tag,
            "revision": revision,
            "tag_message": tag_message,
            "title": title,
            "description": description,
            "pr_num": pr_num,
            "comment": comment,
            "status": status,
            "new_status": new_status,
            "private": private,
            "gated": gated,
            "space_sdk": space_sdk,
        }
    )
    try:
        output, _ = await hf_repo_git_handler(args, session=_session)
        return output
    except Exception as e:
        return f"Error with repo git: {e}"


# ---------------------------------------------------------------------------
# Tool 7: hf_jobs
# ---------------------------------------------------------------------------


@mcp.tool(
    name="hf_jobs",
    description=(
        "Execute Python scripts or Docker containers on HF cloud infrastructure.\n\n"
        "Two modes (mutually exclusive): Python (script + dependencies) or "
        "Docker (command + image).\n\n"
        "Operations: run, ps, logs, inspect, cancel, 'scheduled run', "
        "'scheduled ps', 'scheduled inspect', 'scheduled delete', "
        "'scheduled suspend', 'scheduled resume'."
    ),
)
async def hf_jobs(
    operation: str,
    script: str | None = None,
    dependencies: list[str] | None = None,
    image: str | None = None,
    command: list[str] | None = None,
    hardware_flavor: str | None = None,
    timeout: str | None = None,
    env: dict | None = None,
    trackio_space_id: str | None = None,
    trackio_project: str | None = None,
    namespace: str | None = None,
    job_id: str | None = None,
    scheduled_job_id: str | None = None,
    schedule: str | None = None,
) -> str:
    """Run compute jobs on HF infrastructure.

    Args:
        operation: One of: run, ps, logs, inspect, cancel, 'scheduled run', 'scheduled ps', 'scheduled inspect', 'scheduled delete', 'scheduled suspend', 'scheduled resume'.
        script: Python code, file path, or URL (Python mode). Mutually exclusive with command.
        dependencies: Pip packages to install (e.g. ['transformers', 'torch']).
        image: Docker image.
        command: Docker command as list. Mutually exclusive with script.
        hardware_flavor: Hardware type: cpu-basic, cpu-upgrade, t4-small, t4-medium, a10g-small, a10g-large, a100-large, h100, h100x8.
        timeout: Max runtime (e.g. '8h'). Default: '30m'.
        env: Environment variables dict.
        trackio_space_id: TrackIO dashboard Space ID.
        trackio_project: TrackIO project name.
        namespace: Billing namespace.
        job_id: Job ID (for logs/inspect/cancel).
        scheduled_job_id: Scheduled job ID.
        schedule: Cron schedule (for scheduled run).
    """
    args = _compact(
        {
            "operation": operation,
            "script": script,
            "dependencies": dependencies,
            "image": image,
            "command": command,
            "hardware_flavor": hardware_flavor,
            "timeout": timeout,
            "env": env,
            "trackio_space_id": trackio_space_id,
            "trackio_project": trackio_project,
            "namespace": namespace,
            "job_id": job_id,
            "scheduled_job_id": scheduled_job_id,
            "schedule": schedule,
        }
    )
    try:
        output, _ = await hf_jobs_handler(args, session=_session)
        return output
    except Exception as e:
        return f"Error with HF jobs: {e}"


# ---------------------------------------------------------------------------
# Tool 8: find_hf_api (search_openapi)
# ---------------------------------------------------------------------------


@mcp.tool(
    name="find_hf_api",
    description=(
        "Find HuggingFace Hub REST API endpoints. Returns curl examples with "
        "authentication. Use when you need to call the HF Hub API directly for "
        "operations like uploading/downloading files, managing repos, listing "
        "models/datasets, webhooks, collections, etc.\n\n"
        "Search modes: use 'query' for keyword search, 'tag' to browse a "
        "category, or both."
    ),
)
async def find_hf_api(
    query: str | None = None,
    tag: str | None = None,
) -> str:
    """Search HF API endpoints.

    Args:
        query: Keyword search (e.g. 'upload file', 'create repository', 'list user models').
        tag: API category filter to browse all endpoints in a category.
    """
    args = _compact({"query": query, "tag": tag})
    try:
        output, _ = await search_openapi_handler(args)
        return output
    except Exception as e:
        return f"Error searching API: {e}"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
