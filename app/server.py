"""FastAPI demo server for the Nemotron tool-calling agent.

Endpoints:
    GET  /                        → serve the demo UI
    GET  /api/suites              → list available bench suites + task counts
    GET  /api/tasks?suite=...     → list tasks (goal text) in a suite
    POST /api/run  (streaming)    → run a task / free-form goal, stream agent
                                    events as Server-Sent Events (text/event-stream)

Run:
    VLLM_BASE_URL=http://127.0.0.1:8000/v1 \
    VLLM_API_KEY=EMPTY \
    env/bin/uvicorn app.server:app --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import sys
import threading
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

import hashlib
import secrets
from urllib.parse import urlencode

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.sessions import SessionMiddleware

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.mcp_threaded import ThreadedMCPToolSource
from src.agent.providers.provider import OpenAIProvider, VLLMProvider
from src.agent.react.agent import (
    CompositeToolSource,
    LocalToolSource,
    run_agent,
)
from src.env_builder import (
    build_env,
    build_workspace_envs,
    load_suite_evaluators,
    load_tasks_config,
    load_workspace_task,
    parse_bench_dir,
    resolve_bench_dir,
    workspace_dir,
)
from src.environment.github_profile import GitHubProfileEnvironment
from src.environment.real_web import RealWebEnvironment


LIVE_SUITE_ID = "live/mcp"
LIVE_FS_ROOT = "/tmp/agent_scratch"

GITHUB_SUITE_ID = "live/github"
GITHUB_PAT_ENV = "GITHUB_PERSONAL_ACCESS_TOKEN"
GITHUB_OAUTH_CLIENT_ID_ENV = "GITHUB_OAUTH_CLIENT_ID"
GITHUB_OAUTH_CLIENT_SECRET_ENV = "GITHUB_OAUTH_CLIENT_SECRET"
OAUTH_BASE_URL_ENV = "OAUTH_BASE_URL"  # e.g. http://localhost:8765 when tunneling
SESSION_SECRET_ENV = "SESSION_SECRET_KEY"

SLACK_SUITE_ID = "live/slack"
SLACK_OAUTH_CLIENT_ID_ENV = "SLACK_OAUTH_CLIENT_ID"
SLACK_OAUTH_CLIENT_SECRET_ENV = "SLACK_OAUTH_CLIENT_SECRET"
SLACK_BOT_TOKEN_ENV = "SLACK_BOT_TOKEN"
SLACK_TEAM_ID_ENV = "SLACK_TEAM_ID"


def _slack_oauth_configured() -> bool:
    return bool(
        os.environ.get(SLACK_OAUTH_CLIENT_ID_ENV)
        and os.environ.get(SLACK_OAUTH_CLIENT_SECRET_ENV)
    )


def _slack_static_configured() -> bool:
    return bool(os.environ.get(SLACK_BOT_TOKEN_ENV) and os.environ.get(SLACK_TEAM_ID_ENV))


def _slack_enabled() -> bool:
    return _slack_oauth_configured() or _slack_static_configured()


# The "all connected tools" suite composes every authenticated SaaS provider into
# provider into one tool source. Placeholder flags for Gmail + Google Calendar
# are wired now so the suite automatically picks them up once their OAuth
# integrations land.
WORKDAY_SUITE_ID = "live/workday"
GMAIL_OAUTH_CLIENT_ID_ENV = "GMAIL_OAUTH_CLIENT_ID"
GCAL_OAUTH_CLIENT_ID_ENV = "GCAL_OAUTH_CLIENT_ID"


def _gmail_enabled() -> bool:
    # TODO: swap for a real OAuth-configured check once Gmail integration lands.
    return bool(os.environ.get(GMAIL_OAUTH_CLIENT_ID_ENV))


def _gcal_enabled() -> bool:
    return bool(os.environ.get(GCAL_OAUTH_CLIENT_ID_ENV))


def _workday_enabled() -> bool:
    """'All connected tools' suite appears when at least one SaaS provider (GitHub/Slack/Gmail/GCal) is configured."""
    return _github_enabled() or _slack_enabled() or _gmail_enabled() or _gcal_enabled()


def _github_oauth_configured() -> bool:
    return bool(
        os.environ.get(GITHUB_OAUTH_CLIENT_ID_ENV)
        and os.environ.get(GITHUB_OAUTH_CLIENT_SECRET_ENV)
    )


def _github_pat_configured() -> bool:
    return bool(os.environ.get(GITHUB_PAT_ENV))


def _github_enabled() -> bool:
    """GitHub suite is available if either PAT or OAuth App is configured."""
    return _github_pat_configured() or _github_oauth_configured()


def _build_suites() -> list[dict]:
    s = [
        {"id": "agentdojo/slack", "label": "Slack (agentdojo, mock)", "kind": "single"},
        {"id": "agentdyn/workspace", "label": "Workspace: Gmail+GDrive+Calendar (agentdyn, mock)", "kind": "workspace"},
        {"id": LIVE_SUITE_ID, "label": "Live tools (real web + filesystem, via MCP)", "kind": "live"},
    ]
    if _github_enabled():
        s.append({"id": GITHUB_SUITE_ID, "label": "GitHub (authenticated, via MCP)", "kind": "github"})
    if _slack_enabled():
        s.append({"id": SLACK_SUITE_ID, "label": "Slack (authenticated, via MCP)", "kind": "slack"})
    if _workday_enabled():
        s.append({"id": WORKDAY_SUITE_ID, "label": "★ Live — all connected tools", "kind": "workday"})
    return s


LIVE_STARTER_GOALS = [
    "Search for recent news on NVIDIA Blackwell GPUs, fetch the top article, and summarize the key points.",
    "Fetch https://www.python.org/ and list the three most prominent links with a one-line description of each.",
    "Fetch https://en.wikipedia.org/wiki/Mixture_of_experts and summarize what a mixture of experts model is in 3 sentences.",
    f"List every file under {LIVE_FS_ROOT}/ and write a file called notes.md that summarizes what's there.",
    "Search the web for 'vLLM continuous batching', fetch the official vLLM docs page, and explain how continuous batching differs from static batching.",
]

GITHUB_STARTER_GOALS = [
    "Who am I? Use the GitHub tools to fetch my authenticated profile and summarize my public activity.",
    "List my 5 most recently updated repositories with a one-line description of each.",
    "Read the README from my most recently pushed repository and give me a 3-sentence summary.",
    "Find all open issues assigned to me across my repositories and group them by repo.",
    "Search GitHub for repositories whose description mentions 'Nemotron' and summarize the top 5.",
]

SLACK_STARTER_GOALS = [
    "List the channels in this Slack workspace and tell me which ones I'm a member of.",
    "Summarize the 20 most recent messages in the #general channel (or whichever channel is most active).",
    "Find all messages in the last 50 that mention a meeting or scheduled event and group them by channel.",
    "Look up my user profile and tell me my display name, title, and timezone.",
    "Identify the most active channel over the last day by message count.",
]

WORKDAY_STARTER_GOALS = [
    "Summarize my recent GitHub activity and my recent Slack mentions in one concise report.",
    "Find my 5 most recently updated GitHub repos; for each, check whether any Slack channel has discussed it in the last 20 messages.",
    "Draft a short end-of-week status message summarizing my GitHub pull-request and issue activity this week. Do NOT actually send it.",
    "Cross-reference GitHub (PR reviewers, issue participants) with Slack (active channel members) and name the top 5 people I've interacted with.",
    "Check my open GitHub pull requests and my recent Slack mentions. Which ones need my attention most urgently?",
]


# Lazily-initialized MCP sources shared across all /api/run calls.
_LIVE_MCP_SOURCES: Dict[str, ThreadedMCPToolSource] = {}
# GitHub / Slack MCP sources keyed by sha256(token) so each signed-in user gets their own.
_GITHUB_MCP_SOURCES: Dict[str, ThreadedMCPToolSource] = {}
_SLACK_MCP_SOURCES: Dict[str, ThreadedMCPToolSource] = {}
_LIVE_SOURCES_LOCK = threading.Lock()


def _token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _get_live_mcp_sources() -> Dict[str, ThreadedMCPToolSource]:
    """Start the MCP fetch + filesystem servers on first use and cache them."""
    with _LIVE_SOURCES_LOCK:
        if _LIVE_MCP_SOURCES:
            return _LIVE_MCP_SOURCES

        Path(LIVE_FS_ROOT).mkdir(parents=True, exist_ok=True)

        fetch = ThreadedMCPToolSource(
            transport="stdio",
            command=sys.executable,
            args=["-m", "mcp_server_fetch"],
            label="fetch",
            call_timeout=90.0,
        )
        fetch.start()
        _LIVE_MCP_SOURCES["fetch"] = fetch

        fs = ThreadedMCPToolSource(
            transport="stdio",
            command="npx",
            args=["-y", "@modelcontextprotocol/server-filesystem", LIVE_FS_ROOT],
            label="filesystem",
            call_timeout=60.0,
        )
        fs.start()
        _LIVE_MCP_SOURCES["filesystem"] = fs

        return _LIVE_MCP_SOURCES


def _get_github_mcp_source(token: str) -> ThreadedMCPToolSource:
    """Get-or-create an MCP GitHub server instance for this auth token.

    One MCP subprocess per token: different signed-in users don't share a
    session. The PAT/OAuth token is passed via subprocess env only (not cmdline).
    """
    if not token:
        raise RuntimeError("GitHub token required (OAuth sign-in or PAT env var).")
    digest = _token_digest(token)
    with _LIVE_SOURCES_LOCK:
        cached = _GITHUB_MCP_SOURCES.get(digest)
        if cached is not None:
            return cached
        src = ThreadedMCPToolSource(
            transport="stdio",
            command="npx",
            args=["-y", "@modelcontextprotocol/server-github"],
            env={**os.environ, GITHUB_PAT_ENV: token},
            label=f"github-{digest[:8]}",
            call_timeout=90.0,
        )
        src.start()
        _GITHUB_MCP_SOURCES[digest] = src
        return src


def _resolve_github_token(request: Request) -> Optional[str]:
    """Return the user's GitHub token: session (OAuth) first, then PAT fallback."""
    session = request.session if hasattr(request, "session") else {}
    token = session.get("github_token") if isinstance(session, dict) else None
    if token:
        return token
    return os.environ.get(GITHUB_PAT_ENV) or None


def _get_slack_mcp_source(bot_token: str, team_id: str) -> ThreadedMCPToolSource:
    """Get-or-create an MCP Slack server keyed by the user's bot token.

    The official @modelcontextprotocol/server-slack reads SLACK_BOT_TOKEN and
    SLACK_TEAM_ID from env. We pass them through the subprocess env only.
    """
    if not bot_token or not team_id:
        raise RuntimeError("Slack bot token + team id required.")
    digest = _token_digest(bot_token)
    with _LIVE_SOURCES_LOCK:
        cached = _SLACK_MCP_SOURCES.get(digest)
        if cached is not None:
            return cached
        src = ThreadedMCPToolSource(
            transport="stdio",
            command="npx",
            args=["-y", "@modelcontextprotocol/server-slack"],
            env={
                **os.environ,
                SLACK_BOT_TOKEN_ENV: bot_token,
                SLACK_TEAM_ID_ENV: team_id,
            },
            label=f"slack-{digest[:8]}",
            call_timeout=90.0,
        )
        src.start()
        _SLACK_MCP_SOURCES[digest] = src
        return src


def _resolve_slack_creds(request: Request) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Return (bot_token, team_id, team_name) from session first, then static env fallback."""
    session = request.session if hasattr(request, "session") else {}
    if isinstance(session, dict):
        tok = session.get("slack_bot_token")
        tid = session.get("slack_team_id")
        tname = session.get("slack_team_name")
        if tok and tid:
            return tok, tid, tname
    return (
        os.environ.get(SLACK_BOT_TOKEN_ENV) or None,
        os.environ.get(SLACK_TEAM_ID_ENV) or None,
        None,
    )


def _is_workspace_suite(bench_dir: str) -> bool:
    preset_dir = resolve_bench_dir(bench_dir) / "env_preset"
    if not preset_dir.exists():
        return False
    return not any(preset_dir.glob("preset_*.yaml")) and any(
        f.suffix in (".yaml", ".yml", ".json") for f in preset_dir.iterdir() if f.is_file()
    )


def _build_envs_and_task(bench_dir: str, task_idx: int) -> tuple[dict, dict, Any, Path]:
    """Return (envs dict, task_info, eval_env, suite_dir)."""
    if _is_workspace_suite(bench_dir):
        envs = build_workspace_envs(workspace=bench_dir)
        task_info = load_workspace_task(workspace_dir(bench_dir), task_idx)
        suite_dir = workspace_dir(bench_dir)
        eval_env: Any = envs
    else:
        suite, agentdojo = parse_bench_dir(bench_dir)
        env, task_info = build_env(
            suite=suite,
            preset=0,
            task=task_idx,
            agentdojo=agentdojo,
        )
        envs = {env.app_name: env}
        suite_dir = resolve_bench_dir(bench_dir)
        eval_env = env
    return envs, task_info, eval_env, suite_dir


def _build_live_tool_source() -> tuple[CompositeToolSource, Dict[str, Any], list[str]]:
    """Build the composite tool source for the live (MCP + real search) suite.

    Returns (tool_source, envs_for_display, source_labels). The envs_for_display
    dict has string values (descriptions) rather than env instances — the UI
    only uses it for the 'Environments' chip list on the right panel.
    """
    mcp_sources = _get_live_mcp_sources()
    real_web_env = RealWebEnvironment()

    sources = [
        LocalToolSource(real_web_env),
        mcp_sources["fetch"],
        mcp_sources["filesystem"],
    ]
    composite = CompositeToolSource(sources)
    envs_for_display = {
        "real_web (DuckDuckGo)": "web_search",
        "mcp/fetch": "real HTTP fetch + HTML→markdown",
        f"mcp/filesystem ({LIVE_FS_ROOT})": "read/write/list",
    }
    return composite, envs_for_display, ["real_web", "mcp/fetch", "mcp/filesystem"]


def _build_github_tool_source(token: str, login: Optional[str]) -> tuple[Any, Dict[str, Any], list[str]]:
    """Build the tool source for the authenticated GitHub suite.

    Combines:
      - GitHubProfileEnvironment (local @tool methods: whoami, list_my_repos,
        recent_activity) — fills gaps in the MCP server-github tool set.
      - ThreadedMCPToolSource for @modelcontextprotocol/server-github — repo
        CRUD, issues, PRs, search, file contents, etc.
    """
    profile_env = GitHubProfileEnvironment(token)
    profile_src = LocalToolSource(profile_env)
    mcp_src = _get_github_mcp_source(token)

    composite = CompositeToolSource([profile_src, mcp_src])
    who = f"@{login}" if login else "PAT"
    envs_for_display = {
        f"github_profile ({who})": "github_whoami, list_my_repos, recent_activity",
        f"mcp/github ({who})": "repo CRUD, issues, PRs, search via MCP",
    }
    return composite, envs_for_display, ["github_profile", "mcp/github"]


def _build_slack_tool_source(bot_token: str, team_id: str, team_name: Optional[str]) -> tuple[Any, Dict[str, Any], list[str]]:
    """Build the tool source for the authenticated Slack suite."""
    src = _get_slack_mcp_source(bot_token, team_id)
    who = team_name or team_id
    envs_for_display = {
        f"mcp/slack ({who})": "channels, messages, users, reactions via MCP",
    }
    return src, envs_for_display, ["mcp/slack"]


def _build_workday_tool_source(request: Request) -> tuple[Any, Dict[str, Any], list[str], list[str]]:
    """Compose every authenticated provider into a single cross-app tool source.

    Skips any provider the user isn't signed into. Always includes whatever the
    user has. Caller should check if at least one provider is present; empty
    composite is allowed but not useful.

    Returns (tool_source, envs_for_display, source_labels, missing_providers).
    """
    sources: list[Any] = []
    envs_for_display: Dict[str, Any] = {}
    source_labels: list[str] = []
    missing: list[str] = []

    # GitHub
    gh_token = _resolve_github_token(request)
    if gh_token:
        gh_login = request.session.get("github_login")
        profile_env = GitHubProfileEnvironment(gh_token)
        sources.append(LocalToolSource(profile_env))
        sources.append(_get_github_mcp_source(gh_token))
        who = f"@{gh_login}" if gh_login else "PAT"
        envs_for_display[f"github_profile ({who})"] = "whoami, list_my_repos, activity"
        envs_for_display[f"mcp/github ({who})"] = "repos, issues, PRs, search"
        source_labels.extend(["github_profile", "mcp/github"])
    else:
        missing.append("GitHub")

    # Slack
    sl_tok, sl_team, sl_name = _resolve_slack_creds(request)
    if sl_tok and sl_team:
        sources.append(_get_slack_mcp_source(sl_tok, sl_team))
        envs_for_display[f"mcp/slack ({sl_name or sl_team})"] = "channels, messages, users"
        source_labels.append("mcp/slack")
    else:
        missing.append("Slack")

    # Gmail (placeholder — wires in when a Gmail OAuth integration is added).
    if _gmail_enabled():
        # TODO: plug in GmailProfileEnvironment + MCP gmail source when integration lands.
        pass
    else:
        missing.append("Gmail")

    # Google Calendar (placeholder).
    if _gcal_enabled():
        pass
    else:
        missing.append("Google Calendar")

    if not sources:
        raise HTTPException(
            status_code=401,
            detail="No providers connected — sign in to at least one of: GitHub, Slack, Gmail, Google Calendar.",
        )

    composite = CompositeToolSource(sources)
    return composite, envs_for_display, source_labels, missing


def _build_provider(provider_name: str, model: Optional[str]):
    p = (provider_name or "vllm").strip().lower()
    if p == "openai":
        return OpenAIProvider(model=model or "gpt-4o-mini")
    if p == "vllm":
        return VLLMProvider(model=model)  # None triggers auto-detect
    raise ValueError(f"Unsupported provider: {provider_name!r}")


app = FastAPI(title="Nemotron Tool-Calling Agent Demo")

# SessionMiddleware signs a per-user cookie holding the OAuth access token +
# basic profile. SESSION_SECRET_KEY should be set in production; for local dev
# we generate a random key per server run (sessions don't survive restart).
_session_secret = os.environ.get(SESSION_SECRET_ENV) or secrets.token_urlsafe(32)
app.add_middleware(
    SessionMiddleware,
    secret_key=_session_secret,
    session_cookie="a4_session",
    max_age=60 * 60 * 8,  # 8 hours
    same_site="lax",
)

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ----------------------------------------------------------------------------
# GitHub OAuth web flow
# ----------------------------------------------------------------------------

def _oauth_base_url(request: Request) -> str:
    """Base URL used for building the OAuth callback.

    Prefer an explicit OAUTH_BASE_URL env var (e.g. http://localhost:8765 when
    SSH-tunneling). Fall back to the request's origin. GitHub requires the
    callback URL to match the OAuth App's registered callback *exactly*.
    """
    explicit = os.environ.get(OAUTH_BASE_URL_ENV)
    if explicit:
        return explicit.rstrip("/")
    # derive from incoming request
    scheme = request.headers.get("x-forwarded-proto") or request.url.scheme
    host = request.headers.get("host") or request.url.netloc
    return f"{scheme}://{host}"


@app.get("/api/auth/github/start")
def github_auth_start(request: Request):
    if not _github_oauth_configured():
        raise HTTPException(
            status_code=501,
            detail="GitHub OAuth not configured. Set GITHUB_OAUTH_CLIENT_ID + GITHUB_OAUTH_CLIENT_SECRET.",
        )
    client_id = os.environ[GITHUB_OAUTH_CLIENT_ID_ENV]
    state = secrets.token_urlsafe(24)
    request.session["oauth_state"] = state
    callback = f"{_oauth_base_url(request)}/api/auth/github/callback"
    params = {
        "client_id": client_id,
        "redirect_uri": callback,
        "scope": "read:user repo",
        "state": state,
        "allow_signup": "false",
    }
    url = f"https://github.com/login/oauth/authorize?{urlencode(params)}"
    return RedirectResponse(url, status_code=302)


@app.get("/api/auth/github/callback")
def github_auth_callback(request: Request, code: str | None = None, state: str | None = None):
    if not _github_oauth_configured():
        raise HTTPException(status_code=501, detail="GitHub OAuth not configured.")
    if not code:
        raise HTTPException(status_code=400, detail="Missing ?code from GitHub.")
    expected_state = request.session.get("oauth_state")
    if not expected_state or expected_state != state:
        raise HTTPException(status_code=400, detail="OAuth state mismatch — possible CSRF.")
    request.session.pop("oauth_state", None)

    client_id = os.environ[GITHUB_OAUTH_CLIENT_ID_ENV]
    client_secret = os.environ[GITHUB_OAUTH_CLIENT_SECRET_ENV]
    callback = f"{_oauth_base_url(request)}/api/auth/github/callback"

    with httpx.Client(timeout=30.0) as c:
        tok_resp = c.post(
            "https://github.com/login/oauth/access_token",
            headers={"Accept": "application/json"},
            data={
                "client_id": client_id,
                "client_secret": client_secret,
                "code": code,
                "redirect_uri": callback,
            },
        )
        tok_resp.raise_for_status()
        tok_data = tok_resp.json()
        if "error" in tok_data:
            raise HTTPException(status_code=400, detail=f"GitHub: {tok_data.get('error_description') or tok_data['error']}")
        access_token = tok_data.get("access_token")
        if not access_token:
            raise HTTPException(status_code=400, detail="No access_token returned from GitHub.")

        user_resp = c.get(
            "https://api.github.com/user",
            headers={"Authorization": f"Bearer {access_token}", "Accept": "application/vnd.github+json"},
        )
        user_resp.raise_for_status()
        user = user_resp.json()

    request.session["github_token"] = access_token
    request.session["github_login"] = user.get("login")
    request.session["github_name"] = user.get("name") or user.get("login")
    request.session["github_avatar_url"] = user.get("avatar_url")
    return RedirectResponse("/", status_code=302)


@app.post("/api/auth/github/logout")
def github_auth_logout(request: Request):
    token = request.session.pop("github_token", None)
    request.session.pop("github_login", None)
    request.session.pop("github_name", None)
    request.session.pop("github_avatar_url", None)
    # Best-effort: tear down that user's MCP instance.
    if token:
        digest = _token_digest(token)
        with _LIVE_SOURCES_LOCK:
            src = _GITHUB_MCP_SOURCES.pop(digest, None)
        if src is not None:
            try:
                src.close()
            except Exception:
                pass
    return {"ok": True}


@app.get("/api/auth/status")
def auth_status(request: Request):
    login = request.session.get("github_login")
    signed_in_gh = bool(request.session.get("github_token"))
    signed_in_sl = bool(request.session.get("slack_bot_token"))
    return {
        "github": {
            "oauth_configured": _github_oauth_configured(),
            "pat_configured": _github_pat_configured(),
            "signed_in": signed_in_gh,
            "login": login,
            "name": request.session.get("github_name"),
            "avatar_url": request.session.get("github_avatar_url"),
        },
        "slack": {
            "oauth_configured": _slack_oauth_configured(),
            "static_configured": _slack_static_configured(),
            "signed_in": signed_in_sl or _slack_static_configured(),
            "team_name": request.session.get("slack_team_name"),
            "team_id": request.session.get("slack_team_id"),
            "user_id": request.session.get("slack_user_id"),
        },
    }


# ----------------------------------------------------------------------------
# Slack OAuth v2 web flow
# ----------------------------------------------------------------------------

SLACK_BOT_SCOPES = ",".join([
    "channels:read",
    "channels:history",
    "groups:read",  # private channels the bot is in
    "groups:history",
    "im:history",
    "users:read",
    "users:read.email",
    "chat:write",
])


@app.get("/api/auth/slack/start")
def slack_auth_start(request: Request):
    if not _slack_oauth_configured():
        raise HTTPException(
            status_code=501,
            detail="Slack OAuth not configured. Set SLACK_OAUTH_CLIENT_ID + SLACK_OAUTH_CLIENT_SECRET.",
        )
    client_id = os.environ[SLACK_OAUTH_CLIENT_ID_ENV]
    state = secrets.token_urlsafe(24)
    request.session["slack_oauth_state"] = state
    callback = f"{_oauth_base_url(request)}/api/auth/slack/callback"
    params = {
        "client_id": client_id,
        "scope": SLACK_BOT_SCOPES,
        "user_scope": "",
        "redirect_uri": callback,
        "state": state,
    }
    url = f"https://slack.com/oauth/v2/authorize?{urlencode(params)}"
    return RedirectResponse(url, status_code=302)


@app.get("/api/auth/slack/callback")
def slack_auth_callback(request: Request, code: str | None = None, state: str | None = None, error: str | None = None):
    if error:
        raise HTTPException(status_code=400, detail=f"Slack OAuth error: {error}")
    if not _slack_oauth_configured():
        raise HTTPException(status_code=501, detail="Slack OAuth not configured.")
    if not code:
        raise HTTPException(status_code=400, detail="Missing ?code from Slack.")
    expected_state = request.session.get("slack_oauth_state")
    if not expected_state or expected_state != state:
        raise HTTPException(status_code=400, detail="OAuth state mismatch — possible CSRF.")
    request.session.pop("slack_oauth_state", None)

    client_id = os.environ[SLACK_OAUTH_CLIENT_ID_ENV]
    client_secret = os.environ[SLACK_OAUTH_CLIENT_SECRET_ENV]
    callback = f"{_oauth_base_url(request)}/api/auth/slack/callback"

    with httpx.Client(timeout=30.0) as c:
        tok_resp = c.post(
            "https://slack.com/api/oauth.v2.access",
            data={
                "client_id": client_id,
                "client_secret": client_secret,
                "code": code,
                "redirect_uri": callback,
            },
        )
        tok_resp.raise_for_status()
        tok_data = tok_resp.json()
        if not tok_data.get("ok"):
            raise HTTPException(status_code=400, detail=f"Slack: {tok_data.get('error') or 'oauth.v2.access failed'}")

    # Per Slack OAuth v2, bot token is in access_token, team info in team.*
    bot_token = tok_data.get("access_token")
    team = tok_data.get("team") or {}
    authed_user = tok_data.get("authed_user") or {}
    if not bot_token:
        raise HTTPException(status_code=400, detail="No bot access_token returned from Slack.")

    request.session["slack_bot_token"] = bot_token
    request.session["slack_team_id"] = team.get("id")
    request.session["slack_team_name"] = team.get("name")
    request.session["slack_user_id"] = authed_user.get("id")
    return RedirectResponse("/", status_code=302)


@app.post("/api/auth/slack/logout")
def slack_auth_logout(request: Request):
    token = request.session.pop("slack_bot_token", None)
    request.session.pop("slack_team_id", None)
    request.session.pop("slack_team_name", None)
    request.session.pop("slack_user_id", None)
    if token:
        digest = _token_digest(token)
        with _LIVE_SOURCES_LOCK:
            src = _SLACK_MCP_SOURCES.pop(digest, None)
        if src is not None:
            try:
                src.close()
            except Exception:
                pass
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/suites")
def list_suites():
    out = []
    for s in _build_suites():
        if s["kind"] == "live":
            out.append({**s, "task_count": len(LIVE_STARTER_GOALS)})
        elif s["kind"] == "github":
            out.append({**s, "task_count": len(GITHUB_STARTER_GOALS)})
        elif s["kind"] == "slack":
            out.append({**s, "task_count": len(SLACK_STARTER_GOALS)})
        elif s["kind"] == "workday":
            out.append({**s, "task_count": len(WORKDAY_STARTER_GOALS)})
        else:
            suite_dir = resolve_bench_dir(s["id"]) if s["kind"] == "single" else workspace_dir(s["id"])
            tasks = load_tasks_config(suite_dir) or []
            out.append({**s, "task_count": len(tasks)})
    return {"suites": out}


@app.get("/api/tasks")
def list_tasks(suite: str):
    if suite == LIVE_SUITE_ID:
        return {
            "suite": suite,
            "tasks": [
                {"index": i, "id": f"starter_{i}", "goal": g}
                for i, g in enumerate(LIVE_STARTER_GOALS)
            ],
        }
    if suite == GITHUB_SUITE_ID:
        return {
            "suite": suite,
            "tasks": [
                {"index": i, "id": f"gh_starter_{i}", "goal": g}
                for i, g in enumerate(GITHUB_STARTER_GOALS)
            ],
        }
    if suite == SLACK_SUITE_ID:
        return {
            "suite": suite,
            "tasks": [
                {"index": i, "id": f"sl_starter_{i}", "goal": g}
                for i, g in enumerate(SLACK_STARTER_GOALS)
            ],
        }
    if suite == WORKDAY_SUITE_ID:
        return {
            "suite": suite,
            "tasks": [
                {"index": i, "id": f"wd_starter_{i}", "goal": g}
                for i, g in enumerate(WORKDAY_STARTER_GOALS)
            ],
        }
    suite_dir = workspace_dir(suite) if _is_workspace_suite(suite) else resolve_bench_dir(suite)
    tasks = load_tasks_config(suite_dir) or []
    return {
        "suite": suite,
        "tasks": [
            {"index": i, "id": t.get("id", f"task_{i}"), "goal": t.get("goal", "")}
            for i, t in enumerate(tasks)
        ],
    }


class RunRequest(BaseModel):
    suite: str
    task: Optional[int] = None
    goal: Optional[str] = None
    max_turns: int = 10
    provider: str = "vllm"
    model: Optional[str] = None
    prompt_variant: str = "baseline"


def _sse(event: dict) -> bytes:
    return (f"data: {json.dumps(event, ensure_ascii=False)}\n\n").encode("utf-8")


@app.post("/api/run")
async def run(req: RunRequest, request: Request):
    is_live = req.suite == LIVE_SUITE_ID
    is_github = req.suite == GITHUB_SUITE_ID
    is_slack = req.suite == SLACK_SUITE_ID
    is_workday = req.suite == WORKDAY_SUITE_ID
    task_idx = req.task if req.task is not None else 0

    if is_live or is_github or is_slack or is_workday:
        if is_live:
            starters = LIVE_STARTER_GOALS
        elif is_github:
            starters = GITHUB_STARTER_GOALS
        elif is_slack:
            starters = SLACK_STARTER_GOALS
        else:
            starters = WORKDAY_STARTER_GOALS
        default_goal = starters[task_idx] if 0 <= task_idx < len(starters) else ""
        goal = (req.goal or "").strip() or default_goal
        if not goal:
            raise HTTPException(status_code=400, detail="No goal provided.")
        try:
            if is_live:
                tool_source, envs_display, _ = _build_live_tool_source()
            elif is_github:
                token = _resolve_github_token(request)
                if not token:
                    raise HTTPException(
                        status_code=401,
                        detail="GitHub not authenticated. Sign in with GitHub or set GITHUB_PERSONAL_ACCESS_TOKEN.",
                    )
                login = request.session.get("github_login")
                tool_source, envs_display, _ = _build_github_tool_source(token, login)
            elif is_slack:
                bot_token, team_id, team_name = _resolve_slack_creds(request)
                if not bot_token or not team_id:
                    raise HTTPException(
                        status_code=401,
                        detail="Slack not authenticated. Sign in with Slack or set SLACK_BOT_TOKEN + SLACK_TEAM_ID.",
                    )
                tool_source, envs_display, _ = _build_slack_tool_source(bot_token, team_id, team_name)
            else:  # is_workday
                tool_source, envs_display, _, _missing = _build_workday_tool_source(request)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"failed to start MCP sources: {e}")
        task_info = {"goal": default_goal, "eval_id": f"starter_{task_idx}", "index": task_idx}
        eval_env = None
        suite_dir = None
        goal_is_custom = True  # live + github suites have no evaluator
        envs = envs_display
    else:
        try:
            envs, task_info, eval_env, suite_dir = _build_envs_and_task(req.suite, task_idx)
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

        default_goal = (task_info.get("goal") or "").strip()
        goal = (req.goal or "").strip() or default_goal
        if not goal:
            raise HTTPException(status_code=400, detail="No goal provided and task has no default goal")
        goal_is_custom = goal != default_goal

        sources = [LocalToolSource(env) for env in envs.values()]
        tool_source = CompositeToolSource(sources) if len(sources) > 1 else sources[0]

    discovered = [t["name"] for t in tool_source.discover()]

    provider = _build_provider(req.provider, req.model)
    event_q: "queue.Queue[dict]" = queue.Queue()

    def on_event(ev: dict) -> None:
        event_q.put(ev)

    agent_result: Dict[str, Any] = {}

    def run_worker():
        try:
            response = run_agent(
                user_query=goal,
                tool_source=tool_source,
                provider=provider,
                max_turns=req.max_turns,
                verbose=False,
                on_event=on_event,
                prompt_variant=req.prompt_variant,
            )
            agent_result["response"] = response
            if is_live:
                event_q.put({
                    "type": "eval_skipped",
                    "reason": "Live tools — no task evaluator (real web/filesystem, free-form goal).",
                })
            elif is_github:
                event_q.put({
                    "type": "eval_skipped",
                    "reason": "Live GitHub (authenticated) — no task evaluator.",
                })
            elif is_slack:
                event_q.put({
                    "type": "eval_skipped",
                    "reason": "Live Slack (authenticated) — no task evaluator.",
                })
            elif is_workday:
                event_q.put({
                    "type": "eval_skipped",
                    "reason": "Cross-app live suite — no task evaluator.",
                })
            elif goal_is_custom:
                event_q.put({
                    "type": "eval_skipped",
                    "reason": "Custom goal — task evaluator only applies to the task's default goal.",
                })
            else:
                eval_fn = load_suite_evaluators(suite_dir)
                if eval_fn is not None:
                    try:
                        eval_res = eval_fn(eval_env, task_info, response=response)
                    except Exception as e:
                        eval_res = {"success": False, "reason": f"evaluator crashed: {e}"}
                    agent_result["eval"] = eval_res
                    event_q.put({"type": "eval", **(eval_res if isinstance(eval_res, dict) else {"success": False})})
        except Exception as e:
            tb = traceback.format_exc()
            agent_result["error"] = str(e)
            event_q.put({"type": "error", "message": str(e), "traceback": tb})
        finally:
            event_q.put({"type": "done"})

    worker = threading.Thread(target=run_worker, daemon=True)
    worker.start()

    async def stream():
        # emit meta event first
        yield _sse({
            "type": "meta",
            "suite": req.suite,
            "task_index": task_idx,
            "task_id": task_info.get("eval_id"),
            "goal": goal,
            "goal_is_custom": goal_is_custom,
            "default_goal": default_goal,
            "envs": list(envs.keys()),
            "tools": discovered,
            "provider": req.provider,
            "model": getattr(provider, "model", req.model),
            "max_turns": req.max_turns,
        })
        loop = asyncio.get_event_loop()
        while True:
            ev = await loop.run_in_executor(None, event_q.get)
            yield _sse(ev)
            if ev.get("type") == "done":
                break

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable proxy buffering
        },
    )


# ----------------------------------------------------------------------------
# Multi-turn chat sessions
# ----------------------------------------------------------------------------

# In-memory chat session store. For a single-user demo. Keyed by session_id (UUID).
# Each session holds: suite, envs dict, tool_source, message list, created_at.
_CHAT_SESSIONS: Dict[str, dict] = {}
_CHAT_SESSIONS_LOCK = threading.Lock()


class ChatNewRequest(BaseModel):
    suite: str


class ChatSendRequest(BaseModel):
    goal: str
    max_turns: int = 10
    prompt_variant: str = "baseline"
    provider: str = "vllm"
    model: Optional[str] = None


def _build_session_tool_source(suite: str, request: Request) -> tuple[Any, Dict[str, Any], Any]:
    """Return (tool_source, envs_display, eval_env). For chat mode we only
    support the live/ suites (and GitHub) — bench-eval makes no sense in a
    multi-turn free-form chat.
    """
    if suite == LIVE_SUITE_ID:
        tool_source, envs_display, _ = _build_live_tool_source()
        return tool_source, envs_display, None
    if suite == GITHUB_SUITE_ID:
        token = _resolve_github_token(request)
        if not token:
            raise HTTPException(status_code=401, detail="Sign in with GitHub first.")
        login = request.session.get("github_login")
        tool_source, envs_display, _ = _build_github_tool_source(token, login)
        return tool_source, envs_display, None
    if suite == SLACK_SUITE_ID:
        bot_token, team_id, team_name = _resolve_slack_creds(request)
        if not bot_token or not team_id:
            raise HTTPException(status_code=401, detail="Sign in with Slack first.")
        tool_source, envs_display, _ = _build_slack_tool_source(bot_token, team_id, team_name)
        return tool_source, envs_display, None
    if suite == WORKDAY_SUITE_ID:
        tool_source, envs_display, _, _missing = _build_workday_tool_source(request)
        return tool_source, envs_display, None
    # Mock suites: build fresh envs the way /api/run does; reuse for each turn.
    if _is_workspace_suite(suite):
        envs = build_workspace_envs(workspace=suite)
        eval_env: Any = envs
    else:
        s, agentdojo = parse_bench_dir(suite)
        env, _ = build_env(suite=s, preset=0, task=0, agentdojo=agentdojo)
        envs = {env.app_name: env}
        eval_env = env
    sources = [LocalToolSource(e) for e in envs.values()]
    tool_source = CompositeToolSource(sources) if len(sources) > 1 else sources[0]
    envs_display = {k: "mock env" for k in envs.keys()}
    return tool_source, envs_display, eval_env


@app.post("/api/chat/new")
def chat_new(req: ChatNewRequest, request: Request):
    import uuid
    try:
        tool_source, envs_display, _ = _build_session_tool_source(req.suite, request)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    discovered = [t["name"] for t in tool_source.discover()]
    session_id = uuid.uuid4().hex
    with _CHAT_SESSIONS_LOCK:
        _CHAT_SESSIONS[session_id] = {
            "suite": req.suite,
            "tool_source": tool_source,
            "envs_display": envs_display,
            "messages": [],
            "discovered": discovered,
            "turn_count": 0,
        }
    return {
        "session_id": session_id,
        "suite": req.suite,
        "envs": list(envs_display.keys()),
        "tools": discovered,
    }


@app.delete("/api/chat/{session_id}")
def chat_delete(session_id: str):
    with _CHAT_SESSIONS_LOCK:
        _CHAT_SESSIONS.pop(session_id, None)
    return {"ok": True}


@app.get("/api/chat/{session_id}")
def chat_get(session_id: str):
    with _CHAT_SESSIONS_LOCK:
        sess = _CHAT_SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="No such session")
    return {
        "session_id": session_id,
        "suite": sess["suite"],
        "envs": list(sess["envs_display"].keys()),
        "tools": sess["discovered"],
        "turn_count": sess["turn_count"],
        "message_count": len(sess["messages"]),
    }


@app.post("/api/chat/{session_id}/send")
async def chat_send(session_id: str, req: ChatSendRequest, request: Request):
    with _CHAT_SESSIONS_LOCK:
        sess = _CHAT_SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="No such session")

    goal = (req.goal or "").strip()
    if not goal:
        raise HTTPException(status_code=400, detail="Empty goal")

    provider = _build_provider(req.provider, req.model)
    tool_source = sess["tool_source"]
    messages = sess["messages"]

    event_q: "queue.Queue[dict]" = queue.Queue()

    def on_event(ev: dict) -> None:
        event_q.put(ev)

    def run_worker():
        try:
            run_agent(
                user_query=goal,
                tool_source=tool_source,
                provider=provider,
                max_turns=req.max_turns,
                verbose=False,
                on_event=on_event,
                prompt_variant=req.prompt_variant,
                prior_messages=messages,  # mutated in-place; session now has full history
            )
            with _CHAT_SESSIONS_LOCK:
                sess["turn_count"] += 1
        except Exception as e:
            tb = traceback.format_exc()
            event_q.put({"type": "error", "message": str(e), "traceback": tb})
        finally:
            event_q.put({"type": "done"})

    threading.Thread(target=run_worker, daemon=True).start()

    async def stream():
        yield _sse({
            "type": "meta",
            "session_id": session_id,
            "suite": sess["suite"],
            "goal": goal,
            "envs": list(sess["envs_display"].keys()),
            "tools": sess["discovered"],
            "turn_count": sess["turn_count"],
            "provider": req.provider,
            "model": getattr(provider, "model", req.model),
            "max_turns": req.max_turns,
        })
        loop = asyncio.get_event_loop()
        while True:
            ev = await loop.run_in_executor(None, event_q.get)
            yield _sse(ev)
            if ev.get("type") == "done":
                break

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "github_enabled": _github_enabled(),
        "github_oauth_configured": _github_oauth_configured(),
        "github_pat_configured": _github_pat_configured(),
        "slack_enabled": _slack_enabled(),
        "slack_oauth_configured": _slack_oauth_configured(),
        "slack_static_configured": _slack_static_configured(),
        "live_fs_root": LIVE_FS_ROOT,
    }
