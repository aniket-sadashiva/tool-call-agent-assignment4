"""GitHub profile/self tools that complement the MCP server-github package.

The npm `@modelcontextprotocol/server-github` package exposes repo-CRUD tools
(search_repositories, get_file_contents, create_issue, etc.) but no direct
"who am I" or "list my repos" endpoint. This env adds them so the agent can
answer profile-level questions without hallucinating.

Tools call api.github.com directly using a per-instance OAuth/PAT token
passed into the constructor. Each user session gets its own env instance.
"""

from __future__ import annotations

import json
from typing import Any, Dict

import httpx

from src.environment.basic_env import BasicEnvironment, log_tool_call


_GITHUB_API = "https://api.github.com"


class GitHubProfileEnvironment(BasicEnvironment):
    """Per-user GitHub profile env. Holds a single auth token."""

    def __init__(self, token: str):
        super().__init__(app_name="github_profile")
        if not token:
            raise ValueError("GitHubProfileEnvironment requires a token")
        self._token = token
        self._initialized = True

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    @log_tool_call
    def github_whoami(self) -> str:
        """Return the authenticated GitHub user's public profile.

        Use this to answer 'who am I', 'what is my GitHub username', 'how many
        repos do I have', etc. Returns JSON: login, name, bio, company, location,
        public_repos, followers, following, created_at, html_url.
        """
        try:
            r = httpx.get(f"{_GITHUB_API}/user", headers=self._headers(), timeout=15.0)
            r.raise_for_status()
            u = r.json()
        except httpx.HTTPError as e:
            return f"Error: {e}"
        out = {
            "login": u.get("login"),
            "name": u.get("name"),
            "bio": u.get("bio"),
            "company": u.get("company"),
            "location": u.get("location"),
            "public_repos": u.get("public_repos"),
            "followers": u.get("followers"),
            "following": u.get("following"),
            "created_at": u.get("created_at"),
            "html_url": u.get("html_url"),
        }
        return json.dumps(out, ensure_ascii=False, indent=2)

    @log_tool_call
    def github_list_my_repos(self, sort: str = "updated", per_page: int = 10) -> str:
        """List the authenticated user's repositories (public + private the token can see).

        Use for 'my repos', 'recent repos I worked on', 'my top projects'.

        Args:
            sort: One of created, updated, pushed, full_name. Default: updated.
            per_page: Number of repos to return (1 - 30). Default: 10.
        """
        sort = sort if sort in ("created", "updated", "pushed", "full_name") else "updated"
        n = max(1, min(30, int(per_page)))
        try:
            r = httpx.get(
                f"{_GITHUB_API}/user/repos",
                headers=self._headers(),
                params={"sort": sort, "per_page": n, "affiliation": "owner"},
                timeout=15.0,
            )
            r.raise_for_status()
            repos = r.json()
        except httpx.HTTPError as e:
            return f"Error: {e}"
        out = []
        for repo in repos[:n]:
            out.append({
                "full_name": repo.get("full_name"),
                "description": (repo.get("description") or "").strip()[:200],
                "private": repo.get("private"),
                "fork": repo.get("fork"),
                "language": repo.get("language"),
                "stargazers_count": repo.get("stargazers_count"),
                "pushed_at": repo.get("pushed_at"),
                "html_url": repo.get("html_url"),
            })
        return json.dumps(out, ensure_ascii=False, indent=2)

    @log_tool_call
    def github_my_recent_activity(self, per_page: int = 10) -> str:
        """Return the authenticated user's recent public GitHub events (pushes, PRs, issues, comments).

        Use for 'what have I been working on lately', 'recent public activity'.

        Args:
            per_page: Number of events (1 - 30). Default: 10.
        """
        # Need to know the login; quickly grab it
        try:
            me = httpx.get(f"{_GITHUB_API}/user", headers=self._headers(), timeout=15.0)
            me.raise_for_status()
            login = me.json().get("login")
            if not login:
                return "Error: could not determine authenticated login"
            n = max(1, min(30, int(per_page)))
            r = httpx.get(
                f"{_GITHUB_API}/users/{login}/events/public",
                headers=self._headers(),
                params={"per_page": n},
                timeout=15.0,
            )
            r.raise_for_status()
            events = r.json()
        except httpx.HTTPError as e:
            return f"Error: {e}"
        out = []
        for ev in events[:n]:
            payload = ev.get("payload", {}) or {}
            out.append({
                "type": ev.get("type"),
                "repo": (ev.get("repo") or {}).get("name"),
                "created_at": ev.get("created_at"),
                "ref": payload.get("ref"),
                "action": payload.get("action"),
                "commits": len(payload.get("commits") or []) or None,
                "pr_number": (payload.get("pull_request") or {}).get("number"),
                "issue_number": (payload.get("issue") or {}).get("number"),
            })
        return json.dumps(out, ensure_ascii=False, indent=2)
