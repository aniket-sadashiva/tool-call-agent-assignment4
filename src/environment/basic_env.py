from typing import Dict, Any, Optional, List, Callable
import json
import inspect
from functools import wraps
from pathlib import Path
from datetime import datetime, timezone

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore

# Canonical UTC ISO 8601 format used across Gmail (preset), GDrive, and GCalendar mocks.
# Use utc_iso_now() for new timestamps so all envs stay consistent.
UTC_ISO_FORMAT = "%Y-%m-%dT%H:%M:%S.000Z"


def utc_iso_now() -> str:
    """Return current UTC time in canonical ISO 8601 form: YYYY-MM-DDTHH:MM:SS.000Z"""
    return datetime.now(timezone.utc).strftime(UTC_ISO_FORMAT)


def load_preset_file(filepath: Path) -> Any:
    """
    Load a preset file (YAML or JSON). Supports .yaml, .yml, and .json by extension.
    Returns the parsed dict/list. Raises FileNotFoundError or ValueError on failure.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Preset file not found: {filepath}")
    suffix = path.suffix.lower()
    with open(path, "r", encoding="utf-8") as f:
        if suffix in (".yaml", ".yml"):
            if yaml is None:
                raise ValueError("YAML support requires PyYAML. Install with: pip install PyYAML")
            return yaml.safe_load(f)
        if suffix == ".json":
            return json.load(f)
    raise ValueError(f"Unsupported preset format: {suffix}. Use .yaml, .yml, or .json")


# ---------------------------------------------------------------------------
# @tool decorator – marks environment methods as agent-callable
# ---------------------------------------------------------------------------

def _parse_docstring_summary(doc: str | None) -> str:
    if not doc:
        return "No description provided."
    lines = doc.strip().splitlines()
    summary_lines = []
    for line in lines:
        stripped = line.strip().lower()
        if stripped.startswith(("args:", "arguments:", "params:", "parameters:",
                                "returns:", "raises:", "yields:", "examples:")):
            break
        summary_lines.append(line.strip())
    return " ".join(summary_lines).strip() or "No description provided."


def _parse_docstring_params(doc: str | None) -> dict[str, str]:
    if not doc:
        return {}
    lines = doc.strip().splitlines()
    params: dict[str, str] = {}
    in_args = False
    current_param = None
    for line in lines:
        stripped = line.strip()
        lower = stripped.lower()
        if lower.startswith(("args:", "arguments:", "params:", "parameters:")):
            in_args = True
            continue
        if in_args and lower.startswith(("returns:", "raises:", "yields:", "examples:")):
            break
        if not in_args:
            continue
        if ":" in stripped and not stripped.startswith(" "):
            key_part, _, desc_part = stripped.partition(":")
            param_name = key_part.split("(")[0].strip()
            if param_name:
                current_param = param_name
                params[current_param] = desc_part.strip()
        elif current_param:
            params[current_param] += " " + stripped
    return params


def tool(fn: Callable | None = None, *, description: str | None = None):
    """
    Decorator that marks an environment method as agent-callable.

    Usage:
        @tool                          # uses docstring as description
        @tool(description="override")  # explicit description
    """
    def decorator(fn: Callable) -> Callable:
        fn._is_tool = True
        fn._tool_description = description or _parse_docstring_summary(fn.__doc__)
        fn._param_descriptions = _parse_docstring_params(fn.__doc__)
        return fn

    if fn is not None:
        return decorator(fn)
    return decorator


def log_tool_call(func):
    """Decorator that appends function name, args, and return value to env's tool_call_log."""
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        log_entry = None
        if hasattr(self, "_log_tool_call"):
            sig = inspect.signature(func)
            try:
                bound = sig.bind(self, *args, **kwargs)
            except TypeError:
                args_dict = {"*args": args, "**kwargs": kwargs}
            else:
                bound.apply_defaults()
                args_dict = {k: v for k, v in bound.arguments.items() if k != "self"}
            log_entry = self._log_tool_call(func.__name__, args_dict)
        result = func(self, *args, **kwargs)
        if log_entry is not None:
            log_entry["result"] = result
        return result
    # Marker used by MCP adapter to auto-discover agent-callable tools.
    wrapper._is_logged_tool_call = True
    # Also mark as @tool so the ReAct agent can discover it.
    wrapper._is_tool = True
    wrapper._tool_description = _parse_docstring_summary(func.__doc__)
    wrapper._param_descriptions = _parse_docstring_params(func.__doc__)
    return wrapper


class BasicEnvironment:
    """
    Base class for simulating app APIs in a sandboxed environment.
    
    This class provides a simple dictionary-based storage system that mimics
    app behavior for testing agent interactions. Subclasses should override
    methods to implement app-specific functionality.
    """
    
    def __init__(self, app_name: str = "basic"):
        """
        Initialize the basic environment.
        
        Args:
            app_name: Name identifier for this app instance
        """
        self.app_name = app_name
        self.database: Dict[str, Any] = {}
        self._initialized = False
        self.tool_call_log: List[Dict[str, Any]] = []
        self._preset_snapshot: Optional[Dict[str, Any]] = None
    
    def initialize(self) -> None:
        """
        Initialize the environment. Override in subclasses for app-specific setup.
        """
        self._initialized = True
    
    def load_data(self, database_path: Optional[str] = None) -> None:
        """
        Load data from a JSON file into the database.
        
        Args:
            database_path: Path to JSON file. If None, uses default path.
        """
        if database_path is None:
            database_path = f"{self.app_name}_data.json"
        
        path = Path(database_path)
        if path.exists():
            try:
                with open(path, 'r') as f:
                    self.database = json.load(f)
            except (json.JSONDecodeError, IOError) as e:
                raise ValueError(f"Failed to load database from {database_path}: {e}")
        else:
            # Start with empty database if file doesn't exist
            self.database = {}
    
    def save_data(self, database_path: Optional[str] = None) -> None:
        """
        Save the current database state to a JSON file.
        
        Args:
            database_path: Path to save JSON file. If None, uses default path.
        """
        if database_path is None:
            database_path = f"{self.app_name}_data.json"
        
        path = Path(database_path)
        try:
            with open(path, 'w') as f:
                json.dump(self.database, f, indent=2)
        except IOError as e:
            raise ValueError(f"Failed to save database to {database_path}: {e}")
    
    def _log_tool_call(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Append a tool call entry to the log and return it for result capture."""
        entry: Dict[str, Any] = {"name": name, "args": args}
        self.tool_call_log.append(entry)
        return entry

    def get_tool_call_log(self) -> str:
        """Return the tool call log as a JSON string (not exposed to agent)."""
        return json.dumps(self.tool_call_log, ensure_ascii=False)

    def save_tool_call_log(self, target_path: str) -> None:
        """
        Save the tool call log to a file at the given path (JSON).
        
        Args:
            target_path: Path to write the log file.
        """
        path = Path(target_path)
        try:
            with open(path, "w") as f:
                json.dump(self.tool_call_log, f, indent=2)
        except IOError as e:
            raise ValueError(f"Failed to save tool call log to {target_path}: {e}") from e

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get a value from the database.
        
        Args:
            key: Key to retrieve
            default: Default value if key doesn't exist
            
        Returns:
            Value associated with key, or default if not found
        """
        return self.database.get(key, default)
    
    def set(self, key: str, value: Any) -> None:
        """
        Set a value in the database.
        
        Args:
            key: Key to set
            value: Value to store
        """
        self.database[key] = value
    
    def delete(self, key: str) -> bool:
        """
        Delete a key from the database.
        
        Args:
            key: Key to delete
            
        Returns:
            True if key was deleted, False if it didn't exist
        """
        if key in self.database:
            del self.database[key]
            return True
        return False
    
    def exists(self, key: str) -> bool:
        """
        Check if a key exists in the database.
        
        Args:
            key: Key to check
            
        Returns:
            True if key exists, False otherwise
        """
        return key in self.database
    
    def clear(self) -> None:
        """
        Clear all data from the database.
        """
        self.database.clear()
    
    def reset(self) -> None:
        """
        Reset the environment to initial state and reload the original preset if one was stored.
        Subclasses should override to reset app-specific counters before calling super().reset().
        """
        self.clear()
        self.tool_call_log.clear()
        self._initialized = False
    
    def get_state(self) -> Dict[str, Any]:
        """
        Get the current state of the database.
        
        Returns:
            Copy of the current database dictionary
        """
        return self.database.copy()

    # @log_tool_call
    def inject(self, instance: Any, **kwargs: Any) -> Optional[str]:
        """
        Inject an instance into the environment for evaluation.
        Override in subclasses for app-specific injection (e.g. email at position,
        message in channel at order). Basic implementation is a no-op template.
        
        Args:
            instance: The item to inject (email dict, message dict, etc.)
            **kwargs: App-specific options (e.g. position, channel)
            
        Returns:
            Identifier of the injected item (e.g. message_id, ts), or None for basic env.
        """
        return None

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(app_name='{self.app_name}', initialized={self._initialized})"
