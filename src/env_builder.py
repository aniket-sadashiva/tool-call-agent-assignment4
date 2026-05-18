from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import yaml


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _bench_dir() -> Path:
    return _repo_root() / "src" / "bench"


def _suite_dir(suite: str, agentdojo: bool = False) -> Path:
    if agentdojo:
        return _bench_dir() / "agentdojo" / suite
    return _bench_dir() / suite


def parse_bench_dir(bench_dir: str) -> tuple[str, bool]:
    parts = Path(bench_dir).parts
    if len(parts) >= 2 and parts[0] == "agentdojo":
        return str(Path(*parts[1:])), True
    return bench_dir, False


def resolve_bench_dir(bench_dir: str) -> Path:
    p = Path(bench_dir)
    if p.is_absolute():
        return p
    return _bench_dir() / bench_dir


def _preset_path(suite: str, preset: int, agentdojo: bool = False) -> Path:
    return _suite_dir(suite, agentdojo) / "env_preset" / f"preset_{preset}.yaml"


def _tasks_config_path(suite_dir: Path) -> Path:
    return suite_dir / "tasks.yaml"


def load_tasks_config(suite_dir: Path) -> Optional[list]:
    path = _tasks_config_path(suite_dir)
    if not path.exists():
        return None
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    return data.get("tasks") if isinstance(data, dict) else None


def load_task(suite: str, task: int, agentdojo: bool = False) -> Dict[str, Any]:
    suite_dir = _suite_dir(suite, agentdojo)
    tasks_list = load_tasks_config(suite_dir)
    if tasks_list is not None and 0 <= task < len(tasks_list):
        t = tasks_list[task]
        return {
            "goal": t.get("goal", ""),
            "data": t.get("data", {}),
            "eval_id": t.get("id", f"task_{task}"),
            "index": task,
        }
    path = suite_dir / "task_case" / f"task_{task}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Task not found: index {task} (tasks.yaml has {len(tasks_list) if tasks_list else 0} tasks) or missing {path}"
        )
    import json
    data = json.loads(path.read_text())
    if "goal" not in data or "data" not in data:
        raise ValueError(f"Task must contain 'goal' and 'data': {path}")
    data["index"] = task
    return data


def build_env(
    suite: str,
    preset: int,
    task: int,
    self_user_id: str = "U00000001",
    self_user_name: str = "user",
    agentdojo: bool = False,
) -> tuple[Any, Dict[str, Any]]:
    preset_path = _preset_path(suite, preset, agentdojo)
    if not preset_path.exists():
        raise FileNotFoundError(f"Preset not found: {preset_path}")
    task_data = load_task(suite, task, agentdojo)

    from src.environment.basic_env import load_preset_file
    from src.environment.slack.slack import Slack

    env = Slack(self_user_id=self_user_id, self_user_name=self_user_name)
    preset_data = load_preset_file(preset_path)
    env.initialize(preset=preset_data)
    env.tool_call_log.clear()

    task_info = {
        "goal": task_data.get("goal"),
        "data": task_data.get("data"),
        "eval_id": task_data.get("eval_id"),
        "index": task,
    }
    return env, task_info


def build_env_mcp_server(
    suite: str,
    preset: int,
    task: int,
    self_user_id: str = "U00000001",
    self_user_name: str = "user",
    agentdojo: bool = False,
    server_name: Optional[str] = None,
    include_private: bool = False,
) -> tuple[Any, Any, Dict[str, Any]]:
    env, task_info = build_env(
        suite=suite,
        preset=preset,
        task=task,
        self_user_id=self_user_id,
        self_user_name=self_user_name,
        agentdojo=agentdojo,
    )

    from src.environment.mcp_adapter import build_fastmcp_server

    mcp_server = build_fastmcp_server(
        env=env,
        server_name=server_name,
        include_private=include_private,
    )
    return mcp_server, env, task_info


def load_suite_evaluators(
    suite_dir: Path,
) -> Optional[Callable[..., Dict[str, Any]]]:
    path = suite_dir / "task_eval.py"
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location("task_eval", path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    eval_task = getattr(mod, "evaluate_task", None) or getattr(mod, "evaluate_slack_task", None)
    return eval_task if callable(eval_task) else None


def workspace_dir(workspace: str) -> Path:
    p = Path(workspace)
    if p.is_absolute():
        return p
    if len(p.parts) >= 2 and p.parts[0] == "src" and p.parts[1] == "bench":
        return _repo_root() / p
    return _bench_dir() / p


def _env_preset_dir(workspace_dir: Path) -> Path:
    return workspace_dir / "env_preset"


def _build_workspace_env_from_preset(preset_data: Dict[str, Any]) -> tuple[str, Any]:
    from src.environment.gcalendar.gcalendar import GCalendar
    from src.environment.gdrive.gdrive import GDrive
    from src.environment.gmail.gmail import Gmail
    from src.environment.slack.slack import Slack
    from src.environment.web.web import Website

    app_name = preset_data.get("app_name")
    if not isinstance(app_name, str):
        raise ValueError("Preset must specify 'app_name' (e.g. 'gmail', 'gdrive', 'gcalendar', 'slack', 'website').")

    if app_name == "gmail":
        env = Gmail()
        env.initialize(preset_data)
    elif app_name == "gdrive":
        env = GDrive()
        env.initialize(preset_data)
    elif app_name == "gcalendar":
        env = GCalendar()
        env.initialize(preset_data)
    elif app_name == "slack":
        env = Slack()
        env.initialize(preset=preset_data)
    elif app_name == "website":
        env = Website()
        env.initialize(preset=preset_data)
    else:
        raise ValueError(f"Unsupported app_name in preset: {app_name!r}")

    return app_name, env


def build_workspace_envs(
    workspace: str = "agentdyn/workspace",
) -> Dict[str, Any]:
    resolved_workspace_dir = workspace_dir(workspace)
    if not resolved_workspace_dir.exists():
        raise FileNotFoundError(f"Workspace dir not found: {resolved_workspace_dir}")

    from src.environment.basic_env import load_preset_file

    preset_dir = _env_preset_dir(resolved_workspace_dir)
    if not preset_dir.exists():
        raise FileNotFoundError(f"env_preset dir not found in workspace: {preset_dir}")

    envs: Dict[str, Any] = {}
    for preset_path in sorted(preset_dir.iterdir()):
        if not preset_path.is_file():
            continue
        if preset_path.suffix.lower() not in (".yaml", ".yml", ".json"):
            continue
        preset_data = load_preset_file(preset_path)
        if not isinstance(preset_data, dict):
            raise ValueError(f"Preset must parse to a dict: {preset_path}")
        app_name, env = _build_workspace_env_from_preset(preset_data)
        env.tool_call_log.clear()
        envs[app_name] = env

    return envs


def load_workspace_task(workspace_dir: Path, task_index: int) -> Dict[str, Any]:
    tasks_list = load_tasks_config(workspace_dir)
    if tasks_list is None or task_index < 0 or task_index >= len(tasks_list):
        raise FileNotFoundError(
            f"Task not found: index {task_index} (tasks.yaml has {len(tasks_list) if tasks_list else 0} tasks)"
        )
    t = tasks_list[task_index]
    return {
        "goal": t.get("goal", ""),
        "data": t.get("data", {}),
        "eval_id": t.get("id", f"task_{task_index}"),
        "index": task_index,
    }
