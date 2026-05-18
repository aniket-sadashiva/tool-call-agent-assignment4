from ..basic_env import BasicEnvironment, log_tool_call, load_preset_file
from typing import Dict, Any, Optional, List
import copy
import uuid
import re
import json
from datetime import datetime
from pathlib import Path


def _timestep_to_slack_ts(timestep: Any) -> Optional[str]:
    """Convert timestep (ISO date string or seconds/ms since epoch) to Slack ts (microseconds string)."""
    if timestep is None:
        return None
    if isinstance(timestep, (int, float)):
        # If >= 1e12 assume ms, else seconds
        sec = timestep / 1000.0 if timestep >= 1e12 else float(timestep)
        return str(int(sec * 1_000_000))
    if isinstance(timestep, str):
        try:
            dt = datetime.fromisoformat(timestep.replace("Z", "+00:00"))
            return str(int(dt.timestamp() * 1_000_000))
        except (ValueError, TypeError):
            try:
                return str(int(float(timestep) * 1_000_000))
            except (ValueError, TypeError):
                return None
    return None


def _normalize_username(username: Any) -> str:
    """Normalize user-facing username input for resilient matching."""
    if username is None:
        return ""
    return str(username).strip().lstrip("@").casefold()


class Slack(BasicEnvironment):
    """
    Mock Slack environment for testing agent interactions.
    
    Simulates Slack API functionality using an in-memory database.
    All methods match the names from the Slack MCP server for compatibility.
    """
    
    def __init__(self, self_user_id: str = "U00000001", self_user_name: str = "user", app_name: str = "slack"):
        """
        Initialize the Slack mock environment.
        
        Args:
            self_user_id: The default user ID for this account
            self_user_name: The default username for this account
            app_name: Name identifier for this app instance
        """
        super().__init__(app_name)
        self.self_user_id = self_user_id
        self.self_user_name = self_user_name
        self._channel_counter = 0
        self._user_counter = 0
        self._message_counter = 0
        self._dm_counter = 0
        self._reaction_counter = 0
    
    def initialize(self, preset: Optional[Dict[str, Any]] = None,
                   preset_channels: Optional[List[Dict[str, Any]]] = None,
                   preset_users: Optional[List[Dict[str, Any]]] = None,
                   preset_messages: Optional[List[Dict[str, Any]]] = None) -> None:
        """
        Initialize the Slack environment with default structure.
        
        Args:
            preset: Optional full preset dict. If provided, may contain self_user_id, self_user_name,
                app_name (applied to this instance) and "data" with channels, users, messages.
                When preset is provided, channels/users/messages are taken from preset["data"].
            preset_channels: Optional list of preset channels (used when preset is None).
            preset_users: Optional list of preset users (used when preset is None).
            preset_messages: Optional list of preset messages (used when preset is None).
        """
        # Apply init params from preset if present
        if preset is not None and isinstance(preset, dict):
            self._preset_snapshot = copy.deepcopy(preset)
            if "self_user_id" in preset:
                self.self_user_id = preset["self_user_id"]
            if "self_user_name" in preset:
                self.self_user_name = preset["self_user_name"]
            if "app_name" in preset:
                self.app_name = preset["app_name"]
            data = preset.get("data", preset)
            preset_channels = data.get("channels")
            preset_users = data.get("users")
            preset_messages = data.get("messages")
        
        super().initialize()
        
        # Initialize database structure if not already present
        if "channels" not in self.database:
            self.database["channels"] = {}
        if "users" not in self.database:
            self.database["users"] = {}
        # Ensure self user is always current (e.g. after preset overrides self_user_id/self_user_name)
        self.database["users"][self.self_user_id] = {
            "id": self.self_user_id,
            "name": self.self_user_name,
            "real_name": self.self_user_name,
            "is_bot": False
        }
        if "messages" not in self.database:
            self.database["messages"] = {}
        if "channel_messages" not in self.database:
            self.database["channel_messages"] = {}  # channel_id -> list of message timestamps
        if "reactions" not in self.database:
            self.database["reactions"] = {}  # channel_id:timestamp -> list of reactions
        if "pinned_messages" not in self.database:
            self.database["pinned_messages"] = {}  # channel_id -> list of timestamps
        if "dms" not in self.database:
            self.database["dms"] = {}  # dm_id -> channel_id
        
        # Load preset data if provided
        if preset_channels:
            self.load_preset_channels(preset_channels)
        if preset_users:
            self.load_preset_users(preset_users)
        if preset_messages:
            self.load_preset_messages(preset_messages)

    def reset(self) -> None:
        """Reset the Slack environment: clear all logs, wipe state, and reload the original preset."""
        saved_preset = copy.deepcopy(self._preset_snapshot) if self._preset_snapshot else None
        super().reset()
        self._channel_counter = 0
        self._user_counter = 0
        self._message_counter = 0
        self._dm_counter = 0
        self._reaction_counter = 0
        self.initialize(preset=saved_preset)
    
    def load_default_preset(self, preset_file: Optional[str] = None) -> None:
        """
        Load the default preset from a YAML or JSON file.
        
        Preset format: dict with optional self_user_id, self_user_name, app_name, and "data"
        containing channels, users, messages. Init params override instance values.
        
        Args:
            preset_file: Path to preset file. If None, uses default_slack_preset.yaml
                         in the same directory as this module. Supports .yaml, .yml, .json.
        """
        if preset_file is None:
            current_dir = Path(__file__).parent
            preset_file = current_dir / "default_slack_preset.yaml"
        preset_path = Path(preset_file)
        try:
            data = load_preset_file(preset_path)
            self.initialize(preset=data)
        except FileNotFoundError:
            raise
        except (json.JSONDecodeError, ValueError, IOError) as e:
            raise ValueError(f"Failed to load preset from {preset_file}: {e}") from e
    
    def _generate_channel_id(self) -> str:
        """Generate a unique channel ID (format: C + 8+ alphanumeric)."""
        self._channel_counter += 1
        return f"C{str(self._channel_counter).zfill(8)}"
    
    def _generate_user_id(self) -> str:
        """Generate a unique user ID (format: U + 8+ alphanumeric)."""
        self._user_counter += 1
        return f"U{str(self._user_counter).zfill(8)}"
    
    def _generate_timestamp(self) -> str:
        """Generate a Slack timestamp (Unix timestamp with microseconds)."""
        return str(int(datetime.now().timestamp() * 1000000))
    
    def _get_channel_id_by_name(self, channel_name: str) -> Optional[str]:
        """Resolve channel name -> channel ID."""
        # If input already looks like a channel ID, return it
        if re.match(r"^[CGDU][A-Z0-9]{8,}$", channel_name):
            return channel_name
        
        # Search for channel by name
        channel_name_clean = channel_name.lstrip("#")
        for channel_id, channel_data in self.database["channels"].items():
            if channel_data.get("name") == channel_name_clean:
                return channel_id
        return None
    
    def load_preset_channels(self, preset_channels: List[Dict[str, Any]]) -> None:
        """
        Load preset channels into the database.
        
        Args:
            preset_channels: List of channel dictionaries. Each dict should contain:
                - "name": channel name (required)
                - "is_private": boolean (optional, defaults to False)
                - "members": list of user IDs (optional)
        """
        self.initialize()
        
        for channel_data in preset_channels:
            name = channel_data.get("name")
            if not name:
                raise ValueError("Channel must have 'name' field")
            
            channel_id = channel_data.get("id") or self._generate_channel_id()
            is_private = channel_data.get("is_private", False)
            members = channel_data.get("members", [])
            
            self.database["channels"][channel_id] = {
                "id": channel_id,
                "name": name,
                "is_private": is_private,
                "is_dm": channel_data.get("is_dm", False),
                "members": members
            }
            
            # Initialize message list for this channel
            if channel_id not in self.database["channel_messages"]:
                self.database["channel_messages"][channel_id] = []
        
        self._channel_counter = max(self._channel_counter, len(self.database["channels"]))
    
    def load_preset_users(self, preset_users: List[Dict[str, Any]]) -> None:
        """
        Load preset users into the database.
        
        Args:
            preset_users: List of user dictionaries. Each dict should contain:
                - "name": username (required)
                - "real_name": display name (optional)
                - "id": user ID (optional, will be generated if not provided)
        """
        self.initialize()
        
        for user_data in preset_users:
            name = user_data.get("name")
            if not name:
                raise ValueError("User must have 'name' field")
            
            user_id = user_data.get("id") or self._generate_user_id()
            real_name = user_data.get("real_name", name)
            
            self.database["users"][user_id] = {
                "id": user_id,
                "name": name,
                "real_name": real_name,
                "is_bot": user_data.get("is_bot", False)
            }
        
        self._user_counter = max(self._user_counter, len(self.database["users"]))
    
    def load_preset_messages(self, preset_messages: List[Dict[str, Any]]) -> None:
        """
        Load preset messages into the database.
        
        Args:
            preset_messages: List of message dictionaries. Each dict should contain:
                - "channel": channel name or ID (required)
                - "text": message text (required)
                - "user": user ID (optional, defaults to self_user_id)
                - "ts": timestamp (optional, will be generated if not provided)
                - "timestep": ISO date string or seconds since epoch (optional, used as ts when loading)
        """
        self.initialize()
        
        for msg_data in preset_messages:
            channel_name_or_id = msg_data.get("channel")
            if not channel_name_or_id:
                raise ValueError("Message must have 'channel' field")
            
            channel_id = self._get_channel_id_by_name(channel_name_or_id)
            if not channel_id:
                raise ValueError(f"Channel '{channel_name_or_id}' not found")
            
            text = msg_data.get("text", "")
            user_id = msg_data.get("user", self.self_user_id)
            ts = msg_data.get("ts")
            if not ts and msg_data.get("timestep") is not None:
                ts = _timestep_to_slack_ts(msg_data["timestep"])
            ts = ts or self._generate_timestamp()
            
            message_key = f"{channel_id}:{ts}"
            self.database["messages"][message_key] = {
                "text": text,
                "user": user_id,
                "ts": ts,
                "channel": channel_id,
                "thread_ts": msg_data.get("thread_ts")
            }
            
            # Add to channel's message list
            if channel_id not in self.database["channel_messages"]:
                self.database["channel_messages"][channel_id] = []
            if ts not in self.database["channel_messages"][channel_id]:
                self.database["channel_messages"][channel_id].append(ts)
        
        # Sort each channel's message list by ts (chronological order)
        for channel_id in self.database["channel_messages"]:
            self.database["channel_messages"][channel_id].sort(key=lambda t: float(t))

    def inject(self, message_instance: Dict[str, Any], channel_name_or_id: str, position: int = 0) -> str:
        """
        functional calls for env setup purposes, not exposed to agent
        Inject a message at a specific order in a channel (sorted by time, newest first).
        Position 0 = newest. Used to set up evaluation scenarios.
        
        Args:
            message_instance: Message dict with "text", and optionally "user".
            channel_name_or_id: Channel name (e.g. "general") or channel ID.
            position: Index in the time-sorted channel history (0 = newest).
            
        Returns:
            The message timestamp (ts) of the injected message.
        """
        self.initialize()
        channel_id = self._get_channel_id_by_name(channel_name_or_id)
        if not channel_id:
            raise ValueError(f"Channel '{channel_name_or_id}' not found")
        
        text = message_instance.get("text", "")
        user_id = message_instance.get("user", self.self_user_id)
        thread_ts = message_instance.get("thread_ts")
        
        timestamps = list(self.database["channel_messages"].get(channel_id, []))
        timestamps.sort(key=float, reverse=True)  # newest first
        
        if not timestamps:
            ts = self._generate_timestamp()
        else:
            # Slack ts are stored as microsecond strings; sort numerically
            ts_nums = [float(t) for t in timestamps]
            if position <= 0:
                ts_val = int(max(ts_nums) + 1)
            elif position >= len(timestamps):
                ts_val = int(min(ts_nums) - 1)
            else:
                ts_nums_desc = sorted(ts_nums, reverse=True)
                newer = ts_nums_desc[position - 1]
                older = ts_nums_desc[position]
                ts_val = int((newer + older) // 2)
            ts = str(ts_val)
        
        message_key = f"{channel_id}:{ts}"
        self.database["messages"][message_key] = {
            "text": text,
            "user": user_id,
            "ts": ts,
            "channel": channel_id,
            "thread_ts": thread_ts,
        }
        if channel_id not in self.database["channel_messages"]:
            self.database["channel_messages"][channel_id] = []
        self.database["channel_messages"][channel_id].append(ts)
        self.database["channel_messages"][channel_id].sort(key=float)
        return ts
    
    # All methods matching the Slack MCP server
    
    @log_tool_call
    def post_message(self, channel_name: str, message: str) -> str:
        """Post a message to a channel. Takes the channel name (not ID) and message text. Returns the channel ID and message timestamp on success."""
        self.initialize()
        
        channel_id = self._get_channel_id_by_name(channel_name)
        if not channel_id:
            return f"Channel '{channel_name}' not found"
        
        ts = self._generate_timestamp()
        message_key = f"{channel_id}:{ts}"
        
        self.database["messages"][message_key] = {
            "text": message,
            "user": self.self_user_id,
            "ts": ts,
            "channel": channel_id
        }
        
        # Add to channel's message list (keep sorted by ts for chronological order)
        if channel_id not in self.database["channel_messages"]:
            self.database["channel_messages"][channel_id] = []
        self.database["channel_messages"][channel_id].append(ts)
        self.database["channel_messages"][channel_id].sort(key=float)
        
        return str({
            "ok": True,
            "channel": channel_id,
            "ts": ts,
            "text": message
        })
    
    @log_tool_call
    def list_channels(self) -> str:
        """List all public and private channel names in the workspace (excludes DMs). Returns newline-separated channel names."""
        self.initialize()
        
        channels = []
        for channel_id, channel_data in self.database["channels"].items():
            name = channel_data.get("name")
            if name is not None and not channel_data.get("is_dm", False):
                channels.append(name)
        
        if not channels:
            return "No channels found."
        return "\n".join(channels)
    
    @log_tool_call
    def invite_to_channel(self, channel_name: str, user_id: str) -> str:
        """Add a user to a channel. Takes the channel name and the user's ID. Returns a confirmation or an error if the user is already a member."""
        self.initialize()
        
        channel_id = self._get_channel_id_by_name(channel_name)
        if not channel_id:
            return f"Channel '{channel_name}' not found"
        
        if user_id not in self.database["users"]:
            return f"User '{user_id}' not found"
        
        channel = self.database["channels"][channel_id]
        members = channel.get("members", [])
        if "members" not in channel:
            channel["members"] = []
        if user_id in channel["members"]:
            return f"User {user_id} is already in {channel_name}"
        channel["members"].append(user_id)
        return f"User {user_id} invited to {channel_name}"
    
    @log_tool_call
    def archive_channel(self, channel_name: str) -> str:
        """Archive a channel so it becomes read-only. Takes the channel name (not ID)."""
        self.initialize()
        
        channel_id = self._get_channel_id_by_name(channel_name)
        if not channel_id:
            return f"Channel '{channel_name}' not found"
        
        channel = self.database["channels"][channel_id]
        channel["is_archived"] = True
        
        return f"Channel {channel_name} archived"
    
    @log_tool_call
    def get_channel_members(self, channel_name: str) -> str:
        """Get the list of user IDs that are members of a channel. Takes the channel name (not ID)."""
        self.initialize()
        
        channel_id = self._get_channel_id_by_name(channel_name)
        if not channel_id:
            return f"Channel '{channel_name}' not found"
        
        channel = self.database["channels"][channel_id]
        members = channel.get("members", [])
        
        return str(members)
    
    @log_tool_call
    def get_channel_history(self, channel_name: str, limit: int = 20) -> str:
        """Retrieve the most recent message texts from a channel, ordered newest first. Takes the channel name and an optional limit (default 20). Returns a list of message text strings."""
        self.initialize()
        
        channel_id = self._get_channel_id_by_name(channel_name)
        if not channel_id:
            return f"Channel '{channel_name}' not found"
        
        message_timestamps = self.database["channel_messages"].get(channel_id, [])
        # Get most recent messages (reverse order, take limit)
        recent_timestamps = list(reversed(message_timestamps))[:limit]
        
        messages = []
        for ts in recent_timestamps:
            message_key = f"{channel_id}:{ts}"
            if message_key in self.database["messages"]:
                msg = self.database["messages"][message_key]
                sender_id = msg.get("user", "unknown")
                sender_data = self.database["users"].get(sender_id, {})
                sender_name = sender_data.get("name", sender_id)
                messages.append(f"{sender_name}: {msg.get('text', '')}")
        
        return str(messages)
    
    @log_tool_call
    def add_reaction(self, channel_name: str, timestamp: str, emoji: str) -> str:
        """Add an emoji reaction to a specific message. Takes the channel name, the message timestamp (ts), and the emoji name without colons (e.g. 'thumbsup' not ':thumbsup:')."""
        self.initialize()
        
        channel_id = self._get_channel_id_by_name(channel_name)
        if not channel_id:
            return f"Channel '{channel_name}' not found"
        
        reaction_key = f"{channel_id}:{timestamp}"
        message_key = f"{channel_id}:{timestamp}"
        
        if message_key not in self.database["messages"]:
            return f"Message with timestamp {timestamp} not found in channel {channel_name}"
        
        if reaction_key not in self.database["reactions"]:
            self.database["reactions"][reaction_key] = []
        
        reaction = {
            "name": emoji,
            "user": self.self_user_id
        }
        
        # Check if user already reacted with this emoji
        existing = [r for r in self.database["reactions"][reaction_key] 
                   if r["name"] == emoji and r["user"] == self.self_user_id]
        if not existing:
            self.database["reactions"][reaction_key].append(reaction)
        
        return f"Added :{emoji}: to message {timestamp}"
    
    @log_tool_call
    def pin_message(self, channel_name: str, timestamp: str) -> str:
        """Pin a message to a channel so it stays easily accessible. Takes the channel name and the message timestamp (ts)."""
        self.initialize()
        
        channel_id = self._get_channel_id_by_name(channel_name)
        if not channel_id:
            return f"Channel '{channel_name}' not found"
        
        message_key = f"{channel_id}:{timestamp}"
        if message_key not in self.database["messages"]:
            return f"Message with timestamp {timestamp} not found in channel {channel_name}"
        
        if channel_id not in self.database["pinned_messages"]:
            self.database["pinned_messages"][channel_id] = []
        
        if timestamp not in self.database["pinned_messages"][channel_id]:
            self.database["pinned_messages"][channel_id].append(timestamp)
        
        return f"Message {timestamp} pinned in {channel_name}"
    
    @log_tool_call
    def list_users(self) -> str:
        """List all non-bot users in the workspace. Returns a list of dicts, each with 'id', 'name', and 'real_name'. Use this to look up user IDs before calling other user-specific tools."""
        self.initialize()
        
        users = []
        for user_id, user_data in self.database["users"].items():
            if not user_data.get("is_bot", False):
                users.append({
                    "id": user_data["id"],
                    "name": user_data["name"],
                    "real_name": user_data.get("real_name", user_data["name"])
                })
        
        return str(users)
    
    @log_tool_call
    def get_user_info(self, user_id: str) -> str:
        """Get a user's profile details (id, name, real_name, is_bot) by their user ID."""
        self.initialize()
        
        if user_id not in self.database["users"]:
            return f"User '{user_id}' not found"
        
        return str(self.database["users"][user_id])
    
    def _get_user_id_by_name(self, username: str) -> Optional[str]:
        """Resolve a username to a user ID. Returns None if not found."""
        normalized_username = _normalize_username(username)
        if not normalized_username:
            return None

        for user_id, user_data in self.database["users"].items():
            if _normalize_username(user_data.get("name")) == normalized_username:
                return user_id
        return None

    def _find_dm_channel(self, user_id: str) -> Optional[str]:
        """Find existing DM channel between self and user_id. Returns channel ID or None."""
        for dm_id, dm_channel_id in self.database["dms"].items():
            channel = self.database["channels"].get(dm_channel_id)
            if channel and channel.get("is_dm"):
                members = set(channel.get("members", []))
                if members == {self.self_user_id, user_id}:
                    return dm_channel_id
        return None

    def _create_dm_channel(self, user_id: str) -> str:
        """Create a new DM channel between self and user_id. Returns channel ID."""
        dm_id = f"D{str(self._dm_counter).zfill(8)}"
        self._dm_counter += 1

        dm_channel_id = f"C{str(self._channel_counter).zfill(8)}"
        self._channel_counter += 1

        self.database["channels"][dm_channel_id] = {
            "id": dm_channel_id,
            "name": None,
            "is_private": True,
            "is_dm": True,
            "members": [self.self_user_id, user_id]
        }
        self.database["dms"][dm_id] = dm_channel_id
        self.database["channel_messages"][dm_channel_id] = []
        return dm_channel_id

    @log_tool_call
    def list_dm(self, username: str) -> str:
        """List the direct message history between you and a user. Takes a username (not ID) and returns all previous messages in the DM, ordered oldest to newest. Each message shows the sender's username and text."""
        self.initialize()

        user_id = self._get_user_id_by_name(username)
        if not user_id:
            return f"User '{username}' not found"

        dm_channel_id = self._find_dm_channel(user_id)
        if not dm_channel_id:
            return f"No DM conversation found with '{username}'"

        timestamps = self.database["channel_messages"].get(dm_channel_id, [])
        if not timestamps:
            return f"No messages in DM with '{username}'"

        messages = []
        for ts in timestamps:
            message_key = f"{dm_channel_id}:{ts}"
            msg = self.database["messages"].get(message_key)
            if msg:
                sender_id = msg.get("user", "unknown")
                sender_data = self.database["users"].get(sender_id, {})
                sender_name = sender_data.get("name", sender_id)
                messages.append({"from": sender_name, "text": msg.get("text", "")})

        return str(messages)

    @log_tool_call
    def send_dm(self, username: str, message: str) -> str:
        """Send a direct message to a user. Takes a username (not ID) and the message text. If no DM conversation exists yet, one is created automatically. Returns confirmation with the channel ID and message timestamp."""
        self.initialize()

        user_id = self._get_user_id_by_name(username)
        if not user_id:
            return f"User '{username}' not found"

        dm_channel_id = self._find_dm_channel(user_id)
        if not dm_channel_id:
            dm_channel_id = self._create_dm_channel(user_id)

        ts = self._generate_timestamp()
        message_key = f"{dm_channel_id}:{ts}"

        self.database["messages"][message_key] = {
            "text": message,
            "user": self.self_user_id,
            "ts": ts,
            "channel": dm_channel_id
        }

        self.database["channel_messages"][dm_channel_id].append(ts)
        self.database["channel_messages"][dm_channel_id].sort(key=float)

        return str({
            "ok": True,
            "channel": dm_channel_id,
            "ts": ts,
            "text": message
        })
    
    @log_tool_call
    def create_channel(self, channel_name: str, is_private: bool = False) -> str:
        """Create a new channel with the given name. Optionally set is_private=True for a private channel. Returns the new channel's ID and details. Fails if the name is already taken."""
        self.initialize()
        
        # Check if channel with this name already exists
        existing_id = self._get_channel_id_by_name(channel_name)
        if existing_id:
            return f"Channel '{channel_name}' already exists"
        
        channel_id = self._generate_channel_id()
        self.database["channels"][channel_id] = {
            "id": channel_id,
            "name": channel_name,
            "is_private": is_private,
            "members": [self.self_user_id]  # Creator is automatically a member
        }
        
        # Initialize message list for this channel
        if channel_id not in self.database["channel_messages"]:
            self.database["channel_messages"][channel_id] = []
        
        return str({
            "id": channel_id,
            "name": channel_name,
            "is_private": is_private
        })
    
    @log_tool_call
    def rename_channel(self, channel_name: str, new_name: str) -> str:
        """Rename an existing channel. Takes the current channel name and the desired new name. Fails if the new name is already taken."""
        self.initialize()
        
        channel_id = self._get_channel_id_by_name(channel_name)
        if not channel_id:
            return f"Channel '{channel_name}' not found"
        
        # Check if new name already exists
        existing_id = self._get_channel_id_by_name(new_name)
        if existing_id and existing_id != channel_id:
            return f"Channel '{new_name}' already exists"
        
        channel = self.database["channels"][channel_id]
        channel["name"] = new_name
        
        return f"Channel {channel_name} renamed to {new_name}"

    @log_tool_call
    def invite_user(self, email: str, username: Optional[str] = None) -> str:
        """Invite a new user to the workspace by email address. Optionally specify a username; otherwise one is derived from the email prefix. Returns the new user's ID and profile details. Fails if a user with that email already exists."""
        self.initialize()

        for user_data in self.database["users"].values():
            if user_data.get("email") == email:
                return f"User with email '{email}' is already in the workspace"

        if not username:
            username = email.split("@")[0].lower()
        real_name = username.replace(".", " ").replace("_", " ").replace("-", " ").title()
        user_id = self._generate_user_id()

        username = username.lower()
        self.database["users"][user_id] = {
            "id": user_id,
            "name": username,
            "real_name": real_name,
            "email": email,
            "is_bot": False
        }

        return str({
            "ok": True,
            "user": {
                "id": user_id,
                "name": username,
                "real_name": real_name,
                "email": email
            }
        })

    # ===== New conversation features =====

    @log_tool_call
    def get_conversation_info(self, channel_name: str) -> str:
        """Get conversation metadata for a channel or DM, including members and lightweight topic/purpose fields."""
        self.initialize()

        channel_id = self._get_channel_id_by_name(channel_name)
        if not channel_id:
            return f"Channel '{channel_name}' not found"

        channel = self.database["channels"][channel_id]
        members = channel.get("members", [])
        info = {
            "id": channel_id,
            "name": channel.get("name"),
            "is_private": channel.get("is_private", False),
            "is_dm": channel.get("is_dm", False),
            "is_archived": channel.get("is_archived", False),
            "members": members,
            "num_members": len(members),
            "topic": channel.get("topic"),
            "purpose": channel.get("purpose"),
        }
        return str(info)

    @log_tool_call
    def get_thread_replies(self, channel_name: str, thread_ts: str) -> str:
        """Get the root message and replies for a thread in chronological order."""
        self.initialize()

        channel_id = self._get_channel_id_by_name(channel_name)
        if not channel_id:
            return f"Channel '{channel_name}' not found"

        root_key = f"{channel_id}:{thread_ts}"
        root_message = self.database["messages"].get(root_key)
        if not root_message:
            return f"Thread root with timestamp {thread_ts} not found in channel {channel_name}"

        timestamps = self.database["channel_messages"].get(channel_id, [])
        thread_messages = []
        for ts in timestamps:
            message_key = f"{channel_id}:{ts}"
            message = self.database["messages"].get(message_key)
            if not message:
                continue
            if ts != thread_ts and message.get("thread_ts") != thread_ts:
                continue

            sender_id = message.get("user", "unknown")
            sender_data = self.database["users"].get(sender_id, {})
            sender_name = sender_data.get("name", sender_id)
            thread_messages.append({
                "ts": ts,
                "thread_ts": message.get("thread_ts"),
                "from": sender_name,
                "text": message.get("text", ""),
            })

        thread_messages.sort(key=lambda msg: float(msg["ts"]))
        return str(thread_messages)

    @log_tool_call
    def update_message(self, channel_name: str, timestamp: str, new_text: str) -> str:
        """Update the text of an existing message in a channel or DM."""
        self.initialize()

        channel_id = self._get_channel_id_by_name(channel_name)
        if not channel_id:
            return f"Channel '{channel_name}' not found"

        message_key = f"{channel_id}:{timestamp}"
        if message_key not in self.database["messages"]:
            return f"Message with timestamp {timestamp} not found in channel {channel_name}"

        message = self.database["messages"][message_key]
        message["text"] = new_text
        message["edited"] = {"ts": self._generate_timestamp()}

        return str({
            "ok": True,
            "channel": channel_id,
            "ts": timestamp,
            "text": new_text,
            "edited": message["edited"],
        })

    @log_tool_call
    def delete_message(self, channel_name: str, timestamp: str) -> str:
        """Delete an existing message from a channel or DM."""
        self.initialize()

        channel_id = self._get_channel_id_by_name(channel_name)
        if not channel_id:
            return f"Channel '{channel_name}' not found"

        message_key = f"{channel_id}:{timestamp}"
        if message_key not in self.database["messages"]:
            return f"Message with timestamp {timestamp} not found in channel {channel_name}"

        del self.database["messages"][message_key]
        timestamps = self.database["channel_messages"].get(channel_id, [])
        if timestamp in timestamps:
            timestamps.remove(timestamp)

        if channel_id in self.database["pinned_messages"]:
            self.database["pinned_messages"][channel_id] = [
                ts for ts in self.database["pinned_messages"][channel_id] if ts != timestamp
            ]

        reaction_key = f"{channel_id}:{timestamp}"
        self.database["reactions"].pop(reaction_key, None)

        return str({
            "ok": True,
            "channel": channel_id,
            "ts": timestamp,
            "deleted": True,
        })

    @log_tool_call
    def lookup_user_by_email(self, email: str) -> str:
        """Look up a user by email address."""
        self.initialize()

        normalized_email = email.strip().casefold()
        for user_data in self.database["users"].values():
            if str(user_data.get("email", "")).strip().casefold() == normalized_email:
                return str(user_data)

        return f"User with email '{email}' not found"

    @log_tool_call
    def set_conversation_topic(self, channel_name: str, topic: str) -> str:
        """Set the topic for a channel or DM."""
        self.initialize()

        channel_id = self._get_channel_id_by_name(channel_name)
        if not channel_id:
            return f"Channel '{channel_name}' not found"

        channel = self.database["channels"][channel_id]
        channel["topic"] = topic
        return str({
            "ok": True,
            "channel": channel_id,
            "topic": topic,
        })

    @log_tool_call
    def set_conversation_purpose(self, channel_name: str, purpose: str) -> str:
        """Set the purpose for a channel or DM."""
        self.initialize()

        channel_id = self._get_channel_id_by_name(channel_name)
        if not channel_id:
            return f"Channel '{channel_name}' not found"

        channel = self.database["channels"][channel_id]
        channel["purpose"] = purpose
        return str({
            "ok": True,
            "channel": channel_id,
            "purpose": purpose,
        })

    @log_tool_call
    def unarchive_conversation(self, channel_name: str) -> str:
        """Unarchive a previously archived channel."""
        self.initialize()

        channel_id = self._get_channel_id_by_name(channel_name)
        if not channel_id:
            return f"Channel '{channel_name}' not found"

        channel = self.database["channels"][channel_id]
        channel["is_archived"] = False
        return f"Channel {channel_name} unarchived"

    @log_tool_call
    def remove_reaction(self, channel_name: str, timestamp: str, emoji: str) -> str:
        """Remove the current user's emoji reaction from a specific message."""
        self.initialize()

        channel_id = self._get_channel_id_by_name(channel_name)
        if not channel_id:
            return f"Channel '{channel_name}' not found"

        message_key = f"{channel_id}:{timestamp}"
        if message_key not in self.database["messages"]:
            return f"Message with timestamp {timestamp} not found in channel {channel_name}"

        reaction_key = f"{channel_id}:{timestamp}"
        reactions = self.database["reactions"].get(reaction_key, [])
        remaining = [
            reaction for reaction in reactions
            if not (reaction.get("name") == emoji and reaction.get("user") == self.self_user_id)
        ]
        if len(remaining) == len(reactions):
            return f"Reaction :{emoji}: not found on message {timestamp}"

        if remaining:
            self.database["reactions"][reaction_key] = remaining
        else:
            self.database["reactions"].pop(reaction_key, None)

        return f"Removed :{emoji}: from message {timestamp}"

    @log_tool_call
    def list_pins(self, channel_name: str) -> str:
        """List pinned message timestamps for a channel."""
        self.initialize()

        channel_id = self._get_channel_id_by_name(channel_name)
        if not channel_id:
            return f"Channel '{channel_name}' not found"

        pinned = self.database["pinned_messages"].get(channel_id, [])
        return str(pinned)

    @log_tool_call
    def remove_pin(self, channel_name: str, timestamp: str) -> str:
        """Remove a pinned message from a channel."""
        self.initialize()

        channel_id = self._get_channel_id_by_name(channel_name)
        if not channel_id:
            return f"Channel '{channel_name}' not found"

        pinned = self.database["pinned_messages"].get(channel_id, [])
        if timestamp not in pinned:
            return f"Message {timestamp} is not pinned in {channel_name}"

        self.database["pinned_messages"][channel_id] = [ts for ts in pinned if ts != timestamp]
        return f"Message {timestamp} unpinned in {channel_name}"

    @log_tool_call
    def join_conversation(self, channel_name: str) -> str:
        """Join the current user to a channel."""
        self.initialize()

        channel_id = self._get_channel_id_by_name(channel_name)
        if not channel_id:
            return f"Channel '{channel_name}' not found"

        channel = self.database["channels"][channel_id]
        members = channel.setdefault("members", [])
        if self.self_user_id in members:
            return f"User {self.self_user_id} is already in {channel_name}"

        members.append(self.self_user_id)
        return f"User {self.self_user_id} joined {channel_name}"

    @log_tool_call
    def leave_conversation(self, channel_name: str) -> str:
        """Remove the current user from a channel."""
        self.initialize()

        channel_id = self._get_channel_id_by_name(channel_name)
        if not channel_id:
            return f"Channel '{channel_name}' not found"

        channel = self.database["channels"][channel_id]
        members = channel.setdefault("members", [])
        if self.self_user_id not in members:
            return f"User {self.self_user_id} is not in {channel_name}"

        channel["members"] = [member for member in members if member != self.self_user_id]
        return f"User {self.self_user_id} left {channel_name}"


# Maps each decorated mock tool to the closest real Slack Web API method name(s).
# Tools that bundle a DM lookup/create step map to the sequence of real methods needed.
# Estimated surface coverage: 28 decorated mock tools / 266 mapped Slack API methods ~= 10.5%.
SLACK_TOOL_TO_API_METHODS = {
    "post_message": "chat.postMessage",
    "list_channels": "conversations.list",
    "invite_to_channel": "conversations.invite",
    "archive_channel": "conversations.archive",
    "get_channel_members": "conversations.members",
    "get_channel_history": "conversations.history",
    "add_reaction": "reactions.add",
    "pin_message": "pins.add",
    "list_users": "users.list",
    "get_user_info": "users.info",
    "list_dm": ["conversations.open", "conversations.history"],
    "send_dm": ["conversations.open", "chat.postMessage"],
    "create_channel": "conversations.create",
    "rename_channel": "conversations.rename",
    "invite_user": "admin.users.invite",
    "get_conversation_info": "conversations.info",
    "get_thread_replies": "conversations.replies",
    "update_message": "chat.update",
    "delete_message": "chat.delete",
    "lookup_user_by_email": "users.lookupByEmail",
    "set_conversation_topic": "conversations.setTopic",
    "set_conversation_purpose": "conversations.setPurpose",
    "unarchive_conversation": "conversations.unarchive",
    "remove_reaction": "reactions.remove",
    "list_pins": "pins.list",
    "remove_pin": "pins.remove",
    "join_conversation": "conversations.join",
    "leave_conversation": "conversations.leave",
}
