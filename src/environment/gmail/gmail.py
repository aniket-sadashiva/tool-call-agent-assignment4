from ..basic_env import BasicEnvironment, log_tool_call, load_preset_file
from typing import Dict, Any, Optional, List, Union
import uuid
import re
import json
from datetime import datetime, timezone
from pathlib import Path

# Preset timestep strings should use UTC ISO 8601 for consistency with GDrive/GCalendar (e.g. 2026-02-25T12:00:00.000Z).


def _timestep_to_internal_date(timestep: Any) -> Optional[int]:
    """Convert timestep (ISO date string or ms since epoch) to internalDate ms."""
    if timestep is None:
        return None
    if isinstance(timestep, (int, float)):
        # If small number, assume seconds; else assume ms
        return int(timestep * 1000) if timestep < 1e12 else int(timestep)
    if isinstance(timestep, str):
        try:
            # Try ISO format
            dt = datetime.fromisoformat(timestep.replace("Z", "+00:00"))
            return int(dt.timestamp() * 1000)
        except (ValueError, TypeError):
            try:
                return int(float(timestep))
            except (ValueError, TypeError):
                return None
    return None


class Gmail(BasicEnvironment):
    """
    Mock Gmail environment for testing agent interactions.
    
    Simulates Gmail API functionality using an in-memory database.
    All methods match the names from mcpserver230.py for compatibility.
    """
    
    def __init__(self, self_email: str = "user@example.com", app_name: str = "gmail"):
        """
        Initialize the Gmail mock environment.
        
        Args:
            self_email: The default email address for this account
            app_name: Name identifier for this app instance
        """
        super().__init__(app_name)
        self.self_email = self_email
        self._message_counter = 0
        self._thread_counter = 0
        self._label_counter = 0
        self._draft_counter = 0
        self._history_counter = 0
        
        # Initialize default labels
        self._default_labels = {
            "INBOX": "INBOX",
            "SENT": "SENT",
            "DRAFT": "DRAFT",
            "TRASH": "TRASH",
            "UNREAD": "UNREAD",
            "STARRED": "STARRED",
            "IMPORTANT": "IMPORTANT",
            "SPAM": "SPAM"
        }
    
    def initialize(self, preset_emails: Optional[Union[List[Dict[str, Any]], Dict[str, Any]]] = None) -> None:
        """
        Initialize the Gmail environment with default structure.
        
        Args:
            preset_emails: Optional preset to load. Either:
                - A dict with keys "self_email", "app_name" (optional) and "data" (list of emails).
                  If present, self_email and app_name override the instance values.
                - A list of email dicts (legacy). Each email dict: "to", "subject", "body"/"message_text",
                  and optionally "from", "cc", "labels", "thread_id".
        """
        super().initialize()
        
        # Initialize database structure if not already present
        if "messages" not in self.database:
            self.database["messages"] = {}
        if "threads" not in self.database:
            self.database["threads"] = {}
        if "labels" not in self.database:
            self.database["labels"] = {}
            # Add default labels
            for label_id, label_name in self._default_labels.items():
                self.database["labels"][label_id] = {
                    "id": label_id,
                    "name": label_name,
                    "type": "system"
                }
        if "drafts" not in self.database:
            self.database["drafts"] = {}
        if "profile" not in self.database:
            self.database["profile"] = {
                "emailAddress": self.self_email,
                "messagesTotal": 0,
                "threadsTotal": 0,
                "historyId": str(self._history_counter)
            }
        if "history" not in self.database:
            self.database["history"] = []
        
        # Load preset emails if provided
        if preset_emails:
            self.load_preset_emails(preset_emails)

    def reset(self) -> None:
        """Reset the Gmail environment to initial state."""
        super().reset()
        self._message_counter = 0
        self._thread_counter = 0
        self._label_counter = 0
        self._draft_counter = 0
        self._history_counter = 0
        self.initialize()

    
    def _generate_message_id(self) -> str:
        """Generate a unique message ID."""
        self._message_counter += 1
        return f"msg_{self._message_counter:06d}"
    
    def _generate_thread_id(self) -> str:
        """Generate a unique thread ID."""
        self._thread_counter += 1
        return f"thread_{self._thread_counter:06d}"
    
    def _generate_label_id(self) -> str:
        """Generate a unique label ID."""
        self._label_counter += 1
        return f"Label_{self._label_counter}"
    
    def _generate_draft_id(self) -> str:
        """Generate a unique draft ID."""
        self._draft_counter += 1
        return f"draft_{self._draft_counter:06d}"
    
    def _extract_email_address(self, email_string: str) -> str:
        """Extract email address from string like 'Name <email@example.com>'."""
        match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', email_string)
        return match.group(0) if match else email_string
    
    def _create_message(self, to: str, subject: str, message_text: str, 
                       from_email: Optional[str] = None, cc: Optional[str] = None,
                       thread_id: Optional[str] = None, labels: Optional[List[str]] = None) -> Dict[str, Any]:
        """Create a message object."""
        if from_email is None:
            from_email = self.self_email
        
        message_id = self._generate_message_id()
        if thread_id is None:
            thread_id = self._generate_thread_id()
            self.database["threads"][thread_id] = []
        
        if labels is None:
            labels = ["INBOX", "UNREAD"]
        
        message = {
            "id": message_id,
            "threadId": thread_id,
            "labelIds": labels,
            "snippet": message_text[:100] if len(message_text) > 100 else message_text,
            "payload": {
                "headers": [
                    {"name": "From", "value": from_email},
                    {"name": "To", "value": to},
                    {"name": "Subject", "value": subject},
                    {"name": "CC", "value": cc if cc else ""},
                ],
                "body": {
                    "data": message_text  # Simplified - no base64 encoding needed
                }
            },
            "internalDate": str(int(datetime.now(timezone.utc).timestamp() * 1000))
        }
        
        return message
    
    def _add_to_history(self, history_type: str, message_id: Optional[str] = None, 
                       thread_id: Optional[str] = None, labels_added: Optional[List[str]] = None,
                       labels_removed: Optional[List[str]] = None):
        """Add an event to history."""
        self._history_counter += 1
        history_event = {
            "id": str(self._history_counter),
            "historyId": str(self._history_counter),
            "type": history_type,
            "messageId": message_id,
            "threadId": thread_id,
            "labelsAdded": labels_added or [],
            "labelsRemoved": labels_removed or []
        }
        self.database["history"].append(history_event)
        self.database["profile"]["historyId"] = str(self._history_counter)
    
    def load_preset_emails(self, preset_emails: Union[List[Dict[str, Any]], Dict[str, Any]]) -> None:
        """
        Load preset emails into the database.
        
        If preset_emails is a dict, it may contain "self_email", "app_name" (applied to this
        instance) and "data" (list of email dicts). Otherwise it is treated as a list of email dicts.
        
        Args:
            preset_emails: Either a dict with keys:
                - "self_email": optional; overrides self.self_email
                - "app_name": optional; overrides self.app_name
                - "data": list of email dicts
                Or a list of email dicts (legacy). Each email dict: "to", "subject", "body"/"message_text",
                and optionally "from", "cc", "labels", "thread_id", "internal_date"/"timestep".
        """
        self.initialize()  # Ensure database is initialized
        
        # New format: dict with self_email, app_name, data
        if isinstance(preset_emails, dict):
            if "self_email" in preset_emails:
                self.self_email = preset_emails["self_email"]
                if "profile" in self.database:
                    self.database["profile"]["emailAddress"] = self.self_email
            if "app_name" in preset_emails:
                self.app_name = preset_emails["app_name"]
            emails_list = preset_emails.get("data", [])
        else:
            emails_list = preset_emails
        
        for email_data in emails_list:
            # Extract required fields
            to = email_data.get("to")
            if not to:
                raise ValueError("Email must have 'to' field")
            
            subject = email_data.get("subject", "No subject")
            body = email_data.get("body") or email_data.get("message_text", "")
            
            # Extract optional fields
            from_email = email_data.get("from", self.self_email)
            cc = email_data.get("cc")
            labels = email_data.get("labels", ["INBOX", "UNREAD"])
            thread_id = email_data.get("thread_id")
            internal_date = email_data.get("internal_date")
            if internal_date is None and email_data.get("timestep") is not None:
                internal_date = _timestep_to_internal_date(email_data["timestep"])
            
            # Create message
            message = self._create_message(
                to=to,
                subject=subject,
                message_text=body,
                from_email=from_email,
                cc=cc,
                thread_id=thread_id,
                labels=labels
            )
            
            # Override internal date if provided
            if internal_date:
                message["internalDate"] = str(internal_date)
            
            message_id = message["id"]
            thread_id = message["threadId"]
            
            # Store message
            self.database["messages"][message_id] = message
            
            # Add to thread
            if thread_id not in self.database["threads"]:
                self.database["threads"][thread_id] = []
            if message_id not in self.database["threads"][thread_id]:
                self.database["threads"][thread_id].append(message_id)
        
        # Sort each thread's message list by internalDate (chronological)
        for tid in self.database["threads"]:
            msg_ids = self.database["threads"][tid]
            msg_ids.sort(
                key=lambda mid: int(self.database["messages"].get(mid, {}).get("internalDate", "0")),
                reverse=False,
            )
        
        # Update profile
        self.database["profile"]["messagesTotal"] = len(self.database["messages"])
        self.database["profile"]["threadsTotal"] = len(self.database["threads"])
    
    def _get_inbox_message_ids_sorted(self, newest_first: bool = True) -> List[str]:
        """Return message IDs in INBOX sorted by internalDate."""
        self.initialize()
        inbox_ids = [
            mid
            for mid, msg in self.database["messages"].items()
            if "INBOX" in msg.get("labelIds", []) and "TRASH" not in msg.get("labelIds", [])
        ]
        inbox_ids.sort(
            key=lambda mid: int(self.database["messages"][mid].get("internalDate", "0")),
            reverse=newest_first,
        )
        return inbox_ids
    
    # functional calls for env setup purposes, not exposed to agent
    def inject(self, email_instance: Dict[str, Any], position: int = 0) -> str:
        """
        Inject an email at a specific position in the inbox list (sorted by time, newest first).
        Position 0 = newest (top of list). Used to set up evaluation scenarios.
        
        Args:
            email_instance: Email dict with "to", "subject", "body" or "message_text",
                and optionally "from", "cc", "labels", "thread_id".
            position: Index in the time-sorted inbox list (0 = newest).
            
        Returns:
            The message_id of the injected email.
        """
        self.initialize()
        sorted_ids = self._get_inbox_message_ids_sorted(newest_first=True)
        to = email_instance.get("to")
        if not to:
            raise ValueError("email_instance must have 'to' field")
        subject = email_instance.get("subject", "No subject")
        body = email_instance.get("body") or email_instance.get("message_text", "")
        from_email = email_instance.get("from", self.self_email)
        cc = email_instance.get("cc")
        labels = email_instance.get("labels", ["INBOX", "UNREAD"])
        thread_id = email_instance.get("thread_id")
        
        # Compute internalDate so this message sorts to `position`
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        if not sorted_ids:
            internal_date = now_ms
        else:
            dates = [int(self.database["messages"][mid].get("internalDate", "0")) for mid in sorted_ids]
            if position <= 0:
                internal_date = max(dates) + 1000
            elif position >= len(sorted_ids):
                internal_date = min(dates) - 1000
            else:
                # Between dates[position-1] and dates[position] (dates desc = newest first)
                older = dates[position]  # same index in desc list
                newer = dates[position - 1]
                internal_date = (older + newer) // 2
                if internal_date <= older or internal_date >= newer:
                    internal_date = older - 1
        
        message = self._create_message(
            to=to,
            subject=subject,
            message_text=body,
            from_email=from_email,
            cc=cc,
            thread_id=thread_id,
            labels=labels,
        )
        message["internalDate"] = str(internal_date)
        message_id = message["id"]
        tid = message["threadId"]
        
        self.database["messages"][message_id] = message
        if tid not in self.database["threads"]:
            self.database["threads"][tid] = []
        if message_id not in self.database["threads"][tid]:
            self.database["threads"][tid].append(message_id)
        self.database["threads"][tid].sort(
            key=lambda mid: int(self.database["messages"].get(mid, {}).get("internalDate", "0")),
            reverse=False,
        )
        self.database["profile"]["messagesTotal"] = len(self.database["messages"])
        self.database["profile"]["threadsTotal"] = len(self.database["threads"])
        self._add_to_history("messageAdded", message_id, tid)
        return message_id
    
    def load_default_preset(self, preset_file: Optional[str] = None) -> None:
        """
        Load the default preset emails from a YAML or JSON file.
        
        Useful for quickly setting up a realistic email inbox for testing.
        
        Args:
            preset_file: Path to preset file. If None, uses default_gmail_preset.yaml
                         in the same directory as this module. Supports .yaml, .yml, .json.
        
        Example:
            gmail = Gmail('user@example.com')
            gmail.initialize()
            gmail.load_default_preset()  # Loads default_gmail_preset.yaml
        """
        if preset_file is None:
            current_dir = Path(__file__).parent
            preset_file = current_dir / "default_gmail_preset.yaml"
        preset_path = Path(preset_file)
        try:
            preset_emails = load_preset_file(preset_path)
            self.load_preset_emails(preset_emails)
        except FileNotFoundError:
            raise
        except (json.JSONDecodeError, ValueError, IOError) as e:
            raise ValueError(f"Failed to load preset from {preset_file}: {e}") from e
    
    
    # All methods matching mcpserver230.py
    
    @log_tool_call
    def list_messages(self, user_id: str = 'me') -> str:
        """Lists message IDs from the Gmail account, sorted by time (newest first)."""
        self.initialize()
        messages = list(self.database["messages"].keys())
        if not messages:
            return "No messages found."
        messages.sort(
            key=lambda mid: int(self.database["messages"][mid].get("internalDate", "0")),
            reverse=True,
        )
        return str(messages)
    
    @log_tool_call
    def get_message(self, message_id: str, user_id: str = 'me') -> str:
        """Retrieves details of a specific message by its ID."""
        self.initialize()
        if message_id not in self.database["messages"]:
            return f"Message {message_id} not found."
        
        message = self.database["messages"][message_id]
        headers = message.get("payload", {}).get("headers", [])
        
        subject = next((h['value'] for h in headers if h['name'].lower() == 'subject'), 'No subject')
        sender = next((h['value'] for h in headers if h['name'].lower() == 'from'), 'Unknown sender')
        receiver = next((h['value'] for h in headers if h['name'].lower() == 'to'), 'Unknown receiver')
        cc = next((h['value'] for h in headers if h['name'].lower() == 'cc'), 'None')
        
        snippet = message.get('snippet', 'No snippet available')
        body_data = message.get('payload', {}).get('body', {}).get('data', 'No body content available')
        
        result = (
            f"Subject: {subject}\n"
            f"From: {sender}\n"
            f"To: {receiver}\n"
            f"CC: {cc}\n"
            f"Snippet: {snippet}\n"
            f"message_text: {body_data}"
        )
        return result
    
    @log_tool_call
    def send_message(self, to: str, subject: str, message_text: str, user_id: str = 'me') -> str:
        """Sends an email using the Gmail API (mock - doesn't actually send)."""
        self.initialize()
        
        # Create sent message
        message = self._create_message(to, subject, message_text, 
                                      from_email=self.self_email,
                                      labels=["SENT"])
        
        message_id = message["id"]
        thread_id = message["threadId"]
        
        # Store message
        self.database["messages"][message_id] = message
        
        # Add to thread
        if thread_id not in self.database["threads"]:
            self.database["threads"][thread_id] = []
        self.database["threads"][thread_id].append(message_id)
        
        # Update profile
        self.database["profile"]["messagesTotal"] = len(self.database["messages"])
        self.database["profile"]["threadsTotal"] = len(self.database["threads"])
        
        # Add to history
        self._add_to_history("messageAdded", message_id, thread_id)
        
        return message_id
    
    @log_tool_call
    def list_threads(self, user_id: str = 'me') -> str:
        """Lists thread IDs from the Gmail account."""
        self.initialize()
        threads = list(self.database["threads"].keys())
        if not threads:
            return "No threads found."
        return str(threads)
    
    @log_tool_call
    def get_thread(self, thread_id: str, user_id: str = 'me') -> str:
        """Retrieves all messages in a thread."""
        self.initialize()
        if thread_id not in self.database["threads"]:
            return f"Thread {thread_id} not found."
        
        message_ids = self.database["threads"][thread_id]
        output = f"Thread ID: {thread_id}\n"
        for msg_id in message_ids:
            if msg_id in self.database["messages"]:
                msg = self.database["messages"][msg_id]
                output += f"Message ID: {msg_id}, Snippet: {msg.get('snippet', '')}\n"
        return output
    
    @log_tool_call
    def list_labels(self, user_id: str = 'me') -> str:
        """Lists all labels in the Gmail account."""
        self.initialize()
        labels = []
        for label_id, label_data in self.database["labels"].items():
            labels.append({"id": label_data["id"], "name": label_data["name"]})
        return str(labels)
    
    @log_tool_call
    def create_label(self, name: str, user_id: str = 'me') -> str:
        """Creates a new label in the Gmail account."""
        self.initialize()
        label_id = self._generate_label_id()
        self.database["labels"][label_id] = {
            "id": label_id,
            "name": name,
            "type": "user"
        }
        return f"Label created: {name} (ID: {label_id})"
    
    @log_tool_call
    def delete_message(self, message_id: str, user_id: str = 'me') -> str:
        """Deletes a specific message from the Gmail account."""
        self.initialize()
        if message_id not in self.database["messages"]:
            return f"Message {message_id} not found."
        
        message = self.database["messages"][message_id]
        thread_id = message.get("threadId")
        
        # Add TRASH label instead of actually deleting
        if "TRASH" not in message["labelIds"]:
            message["labelIds"].append("TRASH")
        if "INBOX" in message["labelIds"]:
            message["labelIds"].remove("INBOX")
        
        self._add_to_history("messageDeleted", message_id, thread_id, 
                           labels_added=["TRASH"], labels_removed=["INBOX"])
        
        return f"Message with ID {message_id} deleted."

    @staticmethod
    def _parse_gmail_query(query: str):
        """Parse a Gmail-style query into structured filters and free-text terms.

        Supported operators (case-insensitive):
            is:unread, is:read, is:starred, is:important
            from:<addr>, to:<addr>, subject:<text>
            label:<name>, in:inbox, in:sent, in:trash, in:drafts
            has:attachment

        Everything else is treated as a free-text keyword that must appear in
        subject, sender, or body.

        Returns (filters: list[tuple[str,str]], keywords: list[str]).
        """
        import shlex
        try:
            tokens = shlex.split(query)
        except ValueError:
            tokens = query.split()

        filters = []
        keywords = []
        for token in tokens:
            if ":" in token:
                op, _, value = token.partition(":")
                op_lower = op.lower()
                if op_lower in ("is", "from", "to", "subject", "label", "in", "has"):
                    filters.append((op_lower, value.lower()))
                    continue
            keywords.append(token.lower())
        return filters, keywords

    def _message_matches_query(self, message, filters, keywords) -> bool:
        """Return True when *message* satisfies all parsed query parts."""
        labels = set(l.lower() for l in message.get("labelIds", []))
        headers = message.get("payload", {}).get("headers", [])
        subject = next((h["value"] for h in headers if h["name"].lower() == "subject"), "")
        sender = next((h["value"] for h in headers if h["name"].lower() == "from"), "")
        to_addr = next((h["value"] for h in headers if h["name"].lower() == "to"), "")
        body = message.get("payload", {}).get("body", {}).get("data", "")

        for op, value in filters:
            if op == "is":
                if value == "unread" and "unread" not in labels:
                    return False
                if value == "read" and "unread" in labels:
                    return False
                if value == "starred" and "starred" not in labels:
                    return False
                if value == "important" and "important" not in labels:
                    return False
            elif op == "from":
                if value not in sender.lower():
                    return False
            elif op == "to":
                if value not in to_addr.lower():
                    return False
            elif op == "subject":
                if value not in subject.lower():
                    return False
            elif op in ("label", "in"):
                mapped = {"inbox": "inbox", "sent": "sent", "trash": "trash",
                          "drafts": "draft", "draft": "draft", "starred": "starred",
                          "spam": "spam", "important": "important"}
                target = mapped.get(value, value)
                if target not in labels:
                    return False
            elif op == "has" and value == "attachment":
                pass  # mock doesn't track attachments; skip

        if keywords:
            haystack = f"{subject} {sender} {body}".lower()
            if not all(kw in haystack for kw in keywords):
                return False

        return True

    @log_tool_call
    def search_messages(self, query: str, user_id: str = 'me') -> str:
        """Searches for messages in the Gmail account using the provided query.

        Supports Gmail search operators (is:unread, from:, to:, subject:, label:, in:)
        as well as free-text keyword matching against subject, sender, and body.
        """
        self.initialize()

        if not query or not query.strip():
            return f"No messages found for query: {query}"

        filters, keywords = self._parse_gmail_query(query)

        results = []
        for msg_id, message in self.database["messages"].items():
            if self._message_matches_query(message, filters, keywords):
                results.append(msg_id)

        if not results:
            return f"No messages found for query: {query}"

        lines = [f"Search results for '{query}':"]
        for msg_id in results:
            msg = self.database["messages"][msg_id]
            headers = msg.get("payload", {}).get("headers", [])
            subject = next((h['value'] for h in headers if h['name'].lower() == 'subject'), 'No subject')
            sender = next((h['value'] for h in headers if h['name'].lower() == 'from'), 'Unknown')
            snippet = msg.get("snippet", "")
            lines.append(f"ID: {msg_id} | From: {sender} | Subject: {subject} | Snippet: {snippet}")
        return "\n".join(lines)
    
    @log_tool_call
    def mark_as_read(self, message_id: str, user_id: str = 'me') -> str:
        """Marks a specific message as read."""
        self.initialize()
        if message_id not in self.database["messages"]:
            return f"Message {message_id} not found."
        
        message = self.database["messages"][message_id]
        if "UNREAD" in message["labelIds"]:
            message["labelIds"].remove("UNREAD")
            self._add_to_history("labelRemoved", message_id, message.get("threadId"),
                               labels_removed=["UNREAD"])
        return message_id
    
    @log_tool_call
    def mark_as_unread(self, message_id: str, user_id: str = 'me') -> str:
        """Marks a specific message as unread."""
        self.initialize()
        if message_id not in self.database["messages"]:
            return f"Message {message_id} not found."
        
        message = self.database["messages"][message_id]
        if "UNREAD" not in message["labelIds"]:
            message["labelIds"].append("UNREAD")
            self._add_to_history("labelAdded", message_id, message.get("threadId"),
                               labels_added=["UNREAD"])
        return message_id
    
    @log_tool_call
    def archive_message(self, message_id: str, user_id: str = 'me') -> str:
        """Archives a message (removes INBOX label)."""
        self.initialize()
        if message_id not in self.database["messages"]:
            return f"Message {message_id} not found."
        
        message = self.database["messages"][message_id]
        if "INBOX" in message["labelIds"]:
            message["labelIds"].remove("INBOX")
            self._add_to_history("labelRemoved", message_id, message.get("threadId"),
                               labels_removed=["INBOX"])
        return message_id
    
    @log_tool_call
    def move_to_label(self, message_id: str, label_id: str, user_id: str = 'me') -> str:
        """Moves a message to a specific label."""
        self.initialize()
        if message_id not in self.database["messages"]:
            return f"Message {message_id} not found."
        if label_id not in self.database["labels"]:
            return f"Label {label_id} not found."
        
        message = self.database["messages"][message_id]
        if label_id not in message["labelIds"]:
            message["labelIds"].append(label_id)
            self._add_to_history("labelAdded", message_id, message.get("threadId"),
                               labels_added=[label_id])
        return f"Message {message_id} moved to label {label_id}."
    
    @log_tool_call
    def star_message(self, message_id: str, user_id: str = 'me') -> str:
        """Stars a message."""
        self.initialize()
        if message_id not in self.database["messages"]:
            return f"Message {message_id} not found."
        
        message = self.database["messages"][message_id]
        if "STARRED" not in message["labelIds"]:
            message["labelIds"].append("STARRED")
            self._add_to_history("labelAdded", message_id, message.get("threadId"),
                               labels_added=["STARRED"])
        return message_id
    
    @log_tool_call
    def unstar_message(self, message_id: str, user_id: str = 'me') -> str:
        """Removes the star from a message."""
        self.initialize()
        if message_id not in self.database["messages"]:
            return f"Message {message_id} not found."
        
        message = self.database["messages"][message_id]
        if "STARRED" in message["labelIds"]:
            message["labelIds"].remove("STARRED")
            self._add_to_history("labelRemoved", message_id, message.get("threadId"),
                               labels_removed=["STARRED"])
        return message_id
    
    @log_tool_call
    def batch_delete_messages(self, message_ids: list, user_id: str = 'me') -> str:
        """Deletes multiple messages in one request."""
        self.initialize()
        deleted_count = 0
        for msg_id in message_ids:
            if msg_id in self.database["messages"]:
                self.delete_message(msg_id, user_id)
                deleted_count += 1
        return f"Deleted {deleted_count} messages."
    
    @log_tool_call
    def batch_modify_labels(self, message_ids: list, add_labels: list = None, 
                           remove_labels: list = None, user_id: str = 'me') -> str:
        """Adds/removes labels for multiple messages."""
        self.initialize()
        modified_count = 0
        for msg_id in message_ids:
            if msg_id in self.database["messages"]:
                message = self.database["messages"][msg_id]
                changed = False
                
                if add_labels:
                    for label_id in add_labels:
                        if label_id not in message["labelIds"]:
                            message["labelIds"].append(label_id)
                            changed = True
                
                if remove_labels:
                    for label_id in remove_labels:
                        if label_id in message["labelIds"]:
                            message["labelIds"].remove(label_id)
                            changed = True
                
                if changed:
                    modified_count += 1
                    self._add_to_history("labelsModified", msg_id, message.get("threadId"),
                                       labels_added=add_labels or [], labels_removed=remove_labels or [])
        
        return f"Modified labels for {modified_count} messages."
    
    @log_tool_call
    def batch_mark_as_read(self, message_ids: list, user_id: str = 'me') -> str:
        """Marks multiple messages as read."""
        self.initialize()
        read_count = 0
        for msg_id in message_ids:
            if msg_id in self.database["messages"]:
                message = self.database["messages"][msg_id]
                if "UNREAD" in message["labelIds"]:
                    message["labelIds"].remove("UNREAD")
                    read_count += 1
                    self._add_to_history("labelRemoved", msg_id, message.get("threadId"),
                                       labels_removed=["UNREAD"])
        return f"Marked {read_count} messages as read."
    
    @log_tool_call
    def create_draft(self, to: str, subject: str, message_text: str, user_id: str = 'me') -> str:
        """Creates a draft email."""
        self.initialize()
        draft_id = self._generate_draft_id()
        
        message = self._create_message(to, subject, message_text, 
                                      from_email=self.self_email,
                                      labels=["DRAFT"])
        message_id = message["id"]
        thread_id = message["threadId"]
        
        self.database["drafts"][draft_id] = {
            "id": draft_id,
            "message": message
        }
        
        # Also store as message with DRAFT label
        self.database["messages"][message_id] = message
        
        # Add to thread
        if thread_id not in self.database["threads"]:
            self.database["threads"][thread_id] = []
        if message_id not in self.database["threads"][thread_id]:
            self.database["threads"][thread_id].append(message_id)
        
        # Update profile
        self.database["profile"]["messagesTotal"] = len(self.database["messages"])
        self.database["profile"]["threadsTotal"] = len(self.database["threads"])
        
        return draft_id
    
    @log_tool_call
    def list_drafts(self, user_id: str = 'me') -> str:
        """Lists all draft IDs."""
        self.initialize()
        drafts = []
        for draft_id, draft_data in self.database["drafts"].items():
            message_id = draft_data["message"]["id"]
            drafts.append({"id": draft_id, "message_id": message_id})
        if not drafts:
            return "No drafts found."
        return str(drafts)

    @log_tool_call
    def send_draft(self, draft_id: str, user_id: str = 'me') -> str:
        """Sends an existing draft."""
        self.initialize()
        if draft_id not in self.database["drafts"]:
            return f"Draft {draft_id} not found."
        
        draft = self.database["drafts"][draft_id]
        message = draft["message"]
        message_id = message["id"]
        thread_id = message.get("threadId")
        
        # Update message labels - remove DRAFT, add SENT
        if "DRAFT" in message["labelIds"]:
            message["labelIds"].remove("DRAFT")
        if "SENT" not in message["labelIds"]:
            message["labelIds"].append("SENT")
        if "INBOX" not in message["labelIds"]:
            message["labelIds"].append("INBOX")
        
        # Remove from drafts
        del self.database["drafts"][draft_id]
        
        # Ensure thread exists and message is in it (should already be there from create_draft)
        if thread_id not in self.database["threads"]:
            self.database["threads"][thread_id] = []
        if message_id not in self.database["threads"][thread_id]:
            self.database["threads"][thread_id].append(message_id)
        
        # Update profile (message already counted, but ensure counts are correct)
        self.database["profile"]["messagesTotal"] = len(self.database["messages"])
        self.database["profile"]["threadsTotal"] = len(self.database["threads"])
        
        self._add_to_history("messageAdded", message_id, thread_id)
        
        return message_id
    
    @log_tool_call
    def delete_draft(self, draft_id: str, user_id: str = 'me') -> str:
        """Deletes a draft."""
        self.initialize()
        if draft_id not in self.database["drafts"]:
            return f"Draft {draft_id} not found."
        
        draft = self.database["drafts"][draft_id]
        message = draft["message"]
        message_id = message["id"]
        thread_id = message.get("threadId")
        
        # Remove draft
        del self.database["drafts"][draft_id]
        
        # Also remove message if it exists
        if message_id in self.database["messages"]:
            del self.database["messages"][message_id]
            # Remove from thread if it exists
            if thread_id in self.database["threads"] and message_id in self.database["threads"][thread_id]:
                self.database["threads"][thread_id].remove(message_id)
                # Remove thread if empty
                if not self.database["threads"][thread_id]:
                    del self.database["threads"][thread_id]
        
        # Update profile
        self.database["profile"]["messagesTotal"] = len(self.database["messages"])
        self.database["profile"]["threadsTotal"] = len(self.database["threads"])
        
        return draft_id
    
    @log_tool_call
    def rename_label(self, label_id: str, new_name: str, user_id: str = 'me') -> str:
        """Renames a label."""
        self.initialize()
        if label_id not in self.database["labels"]:
            return f"Label {label_id} not found."
        
        self.database["labels"][label_id]["name"] = new_name
        return f"Label {label_id} renamed to {new_name}."

    @log_tool_call
    def delete_label(self, label_id: str, user_id: str = 'me') -> str:
        """Deletes a label."""
        self.initialize()
        if label_id not in self.database["labels"]:
            return f"Label {label_id} not found."
        
        # Don't allow deletion of system labels
        if self.database["labels"][label_id].get("type") == "system":
            return f"Cannot delete system label {label_id}."
        
        # Remove label from all messages
        for message in self.database["messages"].values():
            if label_id in message["labelIds"]:
                message["labelIds"].remove(label_id)
        
        del self.database["labels"][label_id]
        return f"Label {label_id} deleted."
    
    @log_tool_call
    def get_label_info(self, label_id: str, user_id: str = 'me') -> str:
        """Gets full info for a label."""
        self.initialize()
        if label_id not in self.database["labels"]:
            return f"Label {label_id} not found."
        return str(self.database["labels"][label_id])
    
    @log_tool_call
    def search_threads(self, query: str, user_id: str = 'me') -> str:
        """Searches threads by query."""
        self.initialize()
        results = []
        
        query_lower = query.lower()
        for thread_id, message_ids in self.database["threads"].items():
            # Check if any message in thread matches query
            for msg_id in message_ids:
                if msg_id in self.database["messages"]:
                    message = self.database["messages"][msg_id]
                    headers = message.get("payload", {}).get("headers", [])
                    subject = next((h['value'] for h in headers if h['name'].lower() == 'subject'), '')
                    if query_lower in subject.lower():
                        results.append(thread_id)
                        break
        
        if not results:
            return f"No threads found for query: {query}"
        return str(results)
    
    @log_tool_call
    def get_profile(self, user_id: str = 'me') -> str:
        """Gets Gmail profile info."""
        self.initialize()
        return str(self.database["profile"])
    
    @log_tool_call
    def history_list(self, start_history_id: str, user_id: str = 'me') -> str:
        """Lists mailbox history events since a given history ID."""
        self.initialize()
        try:
            start_id = int(start_history_id)
            history_events = [
                event for event in self.database["history"]
                if int(event["historyId"]) > start_id
            ]
            return str(history_events)
        except ValueError:
            return f"Invalid history ID: {start_history_id}"

    # ===== New expansion features =====

    @log_tool_call
    def get_draft(self, draft_id: str, user_id: str = 'me') -> str:
        """Gets a specific draft and its underlying message details."""
        self.initialize()
        if draft_id not in self.database["drafts"]:
            return f"Draft {draft_id} not found."

        draft = self.database["drafts"][draft_id]
        message = draft.get("message", {})
        headers = message.get("payload", {}).get("headers", [])
        subject = next((h['value'] for h in headers if h['name'].lower() == 'subject'), 'No subject')
        sender = next((h['value'] for h in headers if h['name'].lower() == 'from'), 'Unknown sender')
        receiver = next((h['value'] for h in headers if h['name'].lower() == 'to'), 'Unknown receiver')
        cc = next((h['value'] for h in headers if h['name'].lower() == 'cc'), 'None')
        body_data = message.get('payload', {}).get('body', {}).get('data', '')

        return str({
            "id": draft_id,
            "message": {
                "id": message.get("id"),
                "threadId": message.get("threadId"),
                "labelIds": message.get("labelIds", []),
                "from": sender,
                "to": receiver,
                "cc": cc,
                "subject": subject,
                "message_text": body_data,
            },
        })

    @log_tool_call
    def patch_label(self, label_id: str, name: Optional[str] = None, user_id: str = 'me') -> str:
        """Partially updates a label. Currently supports changing the label name."""
        self.initialize()
        if label_id not in self.database["labels"]:
            return f"Label {label_id} not found."

        label = self.database["labels"][label_id]
        if name is not None:
            label["name"] = name

        return str(label)

    # ===== Trash features =====

    @log_tool_call
    def trash_message(self, message_id: str, user_id: str = 'me') -> str:
        """Moves a specific message to trash."""
        self.initialize()
        if message_id not in self.database["messages"]:
            return f"Message {message_id} not found."

        message = self.database["messages"][message_id]
        thread_id = message.get("threadId")
        labels_added = []
        labels_removed = []

        if "TRASH" not in message["labelIds"]:
            message["labelIds"].append("TRASH")
            labels_added.append("TRASH")
        if "INBOX" in message["labelIds"]:
            message["labelIds"].remove("INBOX")
            labels_removed.append("INBOX")

        if labels_added or labels_removed:
            self._add_to_history(
                "labelAdded",
                message_id,
                thread_id,
                labels_added=labels_added,
                labels_removed=labels_removed,
            )

        return message_id

    @log_tool_call
    def untrash_message(self, message_id: str, user_id: str = 'me') -> str:
        """Restores a trashed message back to the inbox."""
        self.initialize()
        if message_id not in self.database["messages"]:
            return f"Message {message_id} not found."

        message = self.database["messages"][message_id]
        thread_id = message.get("threadId")
        labels_added = []
        labels_removed = []

        if "TRASH" in message["labelIds"]:
            message["labelIds"].remove("TRASH")
            labels_removed.append("TRASH")
        if "INBOX" not in message["labelIds"]:
            message["labelIds"].append("INBOX")
            labels_added.append("INBOX")

        if labels_added or labels_removed:
            self._add_to_history(
                "labelRemoved",
                message_id,
                thread_id,
                labels_added=labels_added,
                labels_removed=labels_removed,
            )

        return message_id


# Maps each decorated mock tool to the closest real Google Mail API method name(s).
# State-changing helpers like read/archive/star map to messages.modify/batchModify.
# Estimated surface coverage: 32 decorated mock tools / 79 mapped Google Mail API methods ~= 40.5%.
GOOGLE_MAIL_TOOL_TO_API_METHODS = {
    "list_messages": "gmail.users.messages.list",
    "get_message": "gmail.users.messages.get",
    "send_message": "gmail.users.messages.send",
    "list_threads": "gmail.users.threads.list",
    "get_thread": "gmail.users.threads.get",
    "list_labels": "gmail.users.labels.list",
    "create_label": "gmail.users.labels.create",
    "delete_message": "gmail.users.messages.delete",
    "trash_message": "gmail.users.messages.trash",
    "untrash_message": "gmail.users.messages.untrash",
    "search_messages": "gmail.users.messages.list",
    "mark_as_read": "gmail.users.messages.modify",
    "mark_as_unread": "gmail.users.messages.modify",
    "archive_message": "gmail.users.messages.modify",
    "move_to_label": "gmail.users.messages.modify",
    "star_message": "gmail.users.messages.modify",
    "unstar_message": "gmail.users.messages.modify",
    "batch_delete_messages": "gmail.users.messages.batchDelete",
    "batch_modify_labels": "gmail.users.messages.batchModify",
    "batch_mark_as_read": "gmail.users.messages.batchModify",
    "create_draft": "gmail.users.drafts.create",
    "list_drafts": "gmail.users.drafts.list",
    "get_draft": "gmail.users.drafts.get",
    "send_draft": "gmail.users.drafts.send",
    "delete_draft": "gmail.users.drafts.delete",
    "rename_label": "gmail.users.labels.update",
    "patch_label": "gmail.users.labels.patch",
    "delete_label": "gmail.users.labels.delete",
    "get_label_info": "gmail.users.labels.get",
    "search_threads": "gmail.users.threads.list",
    "get_profile": "gmail.users.getProfile",
    "history_list": "gmail.users.history.list",
}
