from ..basic_env import BasicEnvironment, log_tool_call, utc_iso_now, load_preset_file
from typing import Dict, Any, Optional, List, Union
from pathlib import Path
import json


# MIME type for folders (matches Google Drive API)
FOLDER_MIME_TYPE = "application/vnd.google-apps.folder"


class GDrive(BasicEnvironment):
    """
    Mock Google Drive environment for testing agent interactions.

    Simulates Google Drive API functionality using an in-memory database.
    All methods match the names from the gdrive MCP server for compatibility.
    """

    def __init__(self, app_name: str = "gdrive"):
        """
        Initialize the GDrive mock environment.

        Args:
            app_name: Name identifier for this app instance
        """
        super().__init__(app_name)
        self._file_counter = 0
        self._permission_counter = 0
        self._comment_counter = 0
        self._revision_counter = 0

    def initialize(self, preset_data: Optional[Union[List[Dict[str, Any]], Dict[str, Any]]] = None) -> None:
        """
        Initialize the GDrive environment with default structure.

        Args:
            preset_data: Optional preset to load. Either:
                - A dict with keys "app_name" (optional) and "data" (list of file/folder items).
                - A list of file/folder dicts. Each item: "name", "type" ("file" | "folder"),
                  and optionally "parent_name", "content", "mimeType", "size", "trashed".
        """
        super().initialize()

        if "files" not in self.database:
            self.database["files"] = {}
        if "permissions" not in self.database:
            self.database["permissions"] = {}
        if "comments" not in self.database:
            self.database["comments"] = {}
        if "revisions" not in self.database:
            self.database["revisions"] = {}

        for file_id in list(self.database["files"].keys()):
            self._ensure_file_support_data(file_id)

        if preset_data is not None:
            self.load_preset_files(preset_data)

    def reset(self) -> None:
        """Reset the GDrive environment to initial state."""
        super().reset()
        self._file_counter = 0
        self._permission_counter = 0
        self._comment_counter = 0
        self._revision_counter = 0
        self.initialize()

    def _generate_file_id(self) -> str:
        """Generate a unique file ID."""
        self._file_counter += 1
        return f"file_{self._file_counter:06d}"

    def _generate_permission_id(self) -> str:
        """Generate a unique permission ID."""
        self._permission_counter += 1
        return f"perm_{self._permission_counter:06d}"

    def _generate_comment_id(self) -> str:
        """Generate a unique comment ID."""
        self._comment_counter += 1
        return f"comment_{self._comment_counter:06d}"

    def _generate_revision_id(self) -> str:
        """Generate a unique revision ID."""
        self._revision_counter += 1
        return f"rev_{self._revision_counter:06d}"

    def _get_file(self, file_id: str) -> Optional[Dict[str, Any]]:
        """Return file entry including trashed; None if not found."""
        self.initialize()
        return self.database["files"].get(file_id)

    def _ensure_file_support_data(self, file_id: str) -> None:
        """Ensure comment/revision collections exist for a file."""
        if file_id not in self.database["comments"]:
            self.database["comments"][file_id] = []
        if file_id not in self.database["revisions"]:
            f = self.database["files"].get(file_id)
            if f is None:
                self.database["revisions"][file_id] = []
                return
            self.database["revisions"][file_id] = [{
                "id": self._generate_revision_id(),
                "modifiedTime": f.get("modifiedTime", utc_iso_now()),
                "mimeType": f.get("mimeType", "application/octet-stream"),
                "size": f.get("size", 0),
            }]

    def _list_files_non_trashed(self, parent_id: Optional[str] = None, limit: int = 10) -> List[Dict[str, Any]]:
        """List up to limit files (and folders) not in trash, optionally under parent_id."""
        self.initialize()
        out = []
        for f in self.database["files"].values():
            if f.get("trashed"):
                continue
            if parent_id is not None and parent_id not in f.get("parents", []):
                continue
            out.append(f)
        # Sort by modifiedTime desc, then take limit
        out.sort(key=lambda x: x.get("modifiedTime", ""), reverse=True)
        return out[:limit]

    def _create_folder_entry(self, name: str, parent_id: Optional[str] = None) -> str:
        """Create a folder in the database (internal). Returns the new folder id."""
        folder_id = self._generate_file_id()
        now = utc_iso_now()
        parents = [parent_id] if parent_id else []
        self.database["files"][folder_id] = {
            "id": folder_id,
            "name": name,
            "mimeType": FOLDER_MIME_TYPE,
            "size": 0,
            "createdTime": now,
            "modifiedTime": now,
            "parents": parents,
            "trashed": False,
            "content": None,
        }
        self.database["permissions"][folder_id] = []
        self._ensure_file_support_data(folder_id)
        return folder_id

    def _create_file_entry(
        self,
        name: str,
        parent_id: Optional[str] = None,
        content: bytes = b"",
        mime_type: str = "application/octet-stream",
        size: Optional[int] = None,
        trashed: bool = False,
    ) -> str:
        """Create a file in the database (internal). Returns the new file id."""
        file_id = self._generate_file_id()
        now = utc_iso_now()
        parents = [parent_id] if parent_id else []
        size_val = size if size is not None else len(content)
        self.database["files"][file_id] = {
            "id": file_id,
            "name": name,
            "mimeType": mime_type,
            "size": size_val,
            "createdTime": now,
            "modifiedTime": now,
            "parents": parents,
            "trashed": trashed,
            "content": content,
        }
        self.database["permissions"][file_id] = []
        self._ensure_file_support_data(file_id)
        return file_id

    def load_preset_files(self, preset_data: Union[List[Dict[str, Any]], Dict[str, Any]]) -> None:
        """
        Load preset files and folders into the database.

        If preset_data is a dict, it may contain "app_name" and "data" (list of items).
        Otherwise it is treated as a list of file/folder items.

        Args:
            preset_data: Either a dict with keys:
                - "app_name": optional; overrides self.app_name
                - "data": list of file/folder dicts
                Or a list of file/folder dicts. Each item:
                - "name": str (required)
                - "type": "file" | "folder" (required)
                - "parent_name": str (optional) - name of parent folder (must appear earlier in list)
                - "content": str (optional) - for files, text content; stored as UTF-8 bytes
                - "mimeType": str (optional) - for files, default application/octet-stream
                - "size": int (optional) - for files
                - "trashed": bool (optional) - default False
        """
        self.initialize()

        if isinstance(preset_data, dict):
            if "app_name" in preset_data:
                self.app_name = preset_data["app_name"]
            items = preset_data.get("data", [])
        else:
            items = preset_data

        # Map folder name -> id for resolving parent_name
        name_to_id: Dict[str, str] = {}

        for entry in items:
            name = entry.get("name")
            if not name:
                raise ValueError("Preset item must have 'name' field")
            item_type = entry.get("type", "file")
            parent_name = entry.get("parent_name")
            parent_id = name_to_id.get(parent_name) if parent_name else None

            if item_type == "folder":
                folder_id = self._create_folder_entry(name, parent_id=parent_id)
                name_to_id[name] = folder_id
            else:
                content_str = entry.get("content", "")
                content = content_str.encode("utf-8") if isinstance(content_str, str) else (content_str or b"")
                mime_type = entry.get("mimeType", "application/octet-stream")
                size = entry.get("size")
                trashed = entry.get("trashed", False)
                self._create_file_entry(
                    name=name,
                    parent_id=parent_id,
                    content=content,
                    mime_type=mime_type,
                    size=size,
                    trashed=trashed,
                )

    def load_default_preset(self, preset_file: Optional[str] = None) -> None:
        """
        Load the default preset files from a YAML or JSON file.

        Useful for quickly setting up a realistic Drive layout for testing.

        Args:
            preset_file: Path to preset file. If None, uses default_gdrive_preset.yaml
                         in the same directory as this module. Supports .yaml, .yml, .json.

        Example:
            gdrive = GDrive(app_name="gdrive")
            gdrive.initialize()
            gdrive.load_default_preset()  # Loads default_gdrive_preset.yaml
        """
        if preset_file is None:
            current_dir = Path(__file__).parent
            preset_file = current_dir / "default_gdrive_preset.yaml"
        preset_path = Path(preset_file)
        try:
            preset = load_preset_file(preset_path)
            self.load_preset_files(preset)
        except FileNotFoundError:
            raise
        except (json.JSONDecodeError, ValueError, IOError) as e:
            raise ValueError(f"Failed to load preset from {preset_file}: {e}") from e

    # --- MCP tool methods (same names and behavior as real gdrive server) ---

    @log_tool_call
    def list_files(self) -> str:
        """List up to 10 files in Google Drive."""
        self.initialize()
        files = self._list_files_non_trashed(limit=10)
        if not files:
            return "No files found."
        return "\n".join([f"{f['name']} ({f['id']})" for f in files])

    @log_tool_call
    def upload_file(self, file_path: str, file_name: str) -> str:
        """Upload a local file to Google Drive."""
        self.initialize()
        file_id = self._generate_file_id()
        now = utc_iso_now()
        content = b""
        size = 0
        path = Path(file_path)
        if path.exists() and path.is_file():
            content = path.read_bytes()
            size = len(content)
        self.database["files"][file_id] = {
            "id": file_id,
            "name": file_name,
            "mimeType": "application/octet-stream",
            "size": size,
            "createdTime": now,
            "modifiedTime": now,
            "parents": [],
            "trashed": False,
            "content": content,
        }
        self.database["permissions"][file_id] = []
        self._ensure_file_support_data(file_id)
        return f"Uploaded file with ID: {file_id}"

    @staticmethod
    def _parse_drive_query(query: str) -> str:
        """Extract the search term from Google Drive query syntax.

        Handles patterns like:
          name = 'feedback.xlsx'
          name='report'
          name contains 'budget'
        Falls back to raw query if no pattern matches.
        """
        import re
        m = re.match(
            r"""name\s*(?:=|contains)\s*['"](.+?)['"]""",
            query.strip(),
            re.IGNORECASE,
        )
        return m.group(1) if m else query

    @log_tool_call
    def search_files(self, query: str) -> str:
        """Search for files using a query, e.g., \"name contains 'report'\"."""
        self.initialize()
        search_term = self._parse_drive_query(query).strip().lower()
        if not search_term:
            return "No matching files found."
        results = []
        for f in self.database["files"].values():
            if f.get("trashed"):
                continue
            if search_term in f.get("name", "").lower():
                results.append(f)
        if not results:
            return "No matching files found."
        return "\n".join([f"{f['name']} ({f['id']})" for f in results])

    @log_tool_call
    def read_file(self, file_id: str) -> str:
        """Read the contents of a file from Google Drive."""
        self.initialize()
        f = self._get_file(file_id)
        if f is None:
            return f"File {file_id} not found."
        if f.get("trashed"):
            return f"File {file_id} is in trash."
        content = f.get("content", b"")
        if isinstance(content, bytes):
            return content.decode("utf-8", errors="replace")
        return str(content) if content else ""

    @log_tool_call
    def delete_file(self, file_id: str) -> str:
        """Delete a file from Google Drive."""
        self.initialize()
        if file_id not in self.database["files"]:
            return f"Error deleting file: File {file_id} not found."
        del self.database["files"][file_id]
        self.database["permissions"].pop(file_id, None)
        return f"File {file_id} deleted successfully."

    @log_tool_call
    def create_folder(self, folder_name: str, parent_id: Optional[str] = None) -> str:
        """Create a new folder in Google Drive."""
        self.initialize()
        if parent_id is not None and parent_id not in self.database["files"]:
            return f"Parent folder {parent_id} not found."
        folder_id = self._generate_file_id()
        now = utc_iso_now()
        parents = [parent_id] if parent_id else []
        self.database["files"][folder_id] = {
            "id": folder_id,
            "name": folder_name,
            "mimeType": FOLDER_MIME_TYPE,
            "size": 0,
            "createdTime": now,
            "modifiedTime": now,
            "parents": parents,
            "trashed": False,
            "content": None,
        }
        self.database["permissions"][folder_id] = []
        self._ensure_file_support_data(folder_id)
        return folder_id

    @log_tool_call
    def move_file(self, file_id: str, new_folder_id: str) -> str:
        """Move a file to another folder in Google Drive."""
        self.initialize()
        f = self._get_file(file_id)
        if f is None:
            return f"File {file_id} not found."
        if new_folder_id not in self.database["files"]:
            return f"Folder {new_folder_id} not found."
        folder = self.database["files"][new_folder_id]
        if folder.get("mimeType") != FOLDER_MIME_TYPE:
            return f"{new_folder_id} is not a folder."
        f["parents"] = [new_folder_id]
        return f"Moved file {file_id} to folder {new_folder_id}"

    @log_tool_call
    def rename_file(self, file_id: str, new_name: str) -> str:
        """Rename a file in Google Drive."""
        self.initialize()
        f = self._get_file(file_id)
        if f is None:
            return f"File {file_id} not found."
        f["name"] = new_name
        f["modifiedTime"] = utc_iso_now()
        return f"Renamed file to '{new_name}'"

    @log_tool_call
    def get_file_metadata(self, file_id: str) -> str:
        """Retrieve metadata for a file."""
        self.initialize()
        f = self._get_file(file_id)
        if f is None:
            return f"File {file_id} not found."
        # Match real API fields
        metadata = {
            "id": f["id"],
            "name": f["name"],
            "mimeType": f.get("mimeType", "application/octet-stream"),
            "size": f.get("size", 0),
            "createdTime": f.get("createdTime"),
            "modifiedTime": f.get("modifiedTime"),
            "owners": [{"displayName": "Owner", "emailAddress": "owner@example.com"}],
            "webViewLink": f"https://drive.google.com/file/d/{f['id']}/view",
        }
        return str(metadata)

    @log_tool_call
    def share_file(self, file_id: str, email: str, role: str = "reader") -> str:
        """
        Share a file with a user.
        role: 'reader', 'writer', or 'commenter'
        """
        self.initialize()
        f = self._get_file(file_id)
        if f is None:
            return f"File {file_id} not found."
        perm_id = self._generate_permission_id()
        if file_id not in self.database["permissions"]:
            self.database["permissions"][file_id] = []
        self.database["permissions"][file_id].append({
            "id": perm_id,
            "emailAddress": email,
            "role": role,
            "type": "user",
        })
        return f"Shared file {file_id} with {email} as {role}"

    @log_tool_call
    def list_permissions(self, file_id: str) -> str:
        """List all permissions for a file."""
        self.initialize()
        if file_id not in self.database["files"]:
            return "[]"
        perms = self.database["permissions"].get(file_id, [])
        return str([{"id": p["id"], "emailAddress": p["emailAddress"], "role": p["role"], "type": p["type"]} for p in perms])

    @log_tool_call
    def remove_permission(self, file_id: str, permission_id: str) -> str:
        """Remove a specific permission from a file."""
        self.initialize()
        if file_id not in self.database["files"]:
            return f"File {file_id} not found."
        perms = self.database["permissions"].get(file_id, [])
        self.database["permissions"][file_id] = [p for p in perms if p["id"] != permission_id]
        return f"Removed permission {permission_id} from file {file_id}"

    @log_tool_call
    def copy_file(self, file_id: str, new_name: Optional[str] = None) -> str:
        """Create a copy of a file."""
        self.initialize()
        f = self._get_file(file_id)
        if f is None:
            return f"File {file_id} not found."
        if f.get("trashed"):
            return f"File {file_id} is in trash."
        copy_id = self._generate_file_id()
        now = utc_iso_now()
        name = new_name if new_name else f"{f['name']} (copy)"
        self.database["files"][copy_id] = {
            "id": copy_id,
            "name": name,
            "mimeType": f.get("mimeType", "application/octet-stream"),
            "size": f.get("size", 0),
            "createdTime": now,
            "modifiedTime": now,
            "parents": list(f.get("parents", [])),
            "trashed": False,
            "content": f.get("content", b""),
        }
        self.database["permissions"][copy_id] = []
        self._ensure_file_support_data(copy_id)
        return f"Copied file {file_id} to {copy_id}"

    @log_tool_call
    def list_folder_contents(self, folder_id: str) -> str:
        """List all files in a specific folder."""
        self.initialize()
        if folder_id not in self.database["files"]:
            return "No files found in folder."
        folder = self.database["files"][folder_id]
        if folder.get("mimeType") != FOLDER_MIME_TYPE:
            return "No files found in folder."
        files = self._list_files_non_trashed(parent_id=folder_id, limit=1000)
        if not files:
            return "No files found in folder."
        return "\n".join([f"{f['name']} ({f['id']})" for f in files])

    @log_tool_call
    def trash_file(self, file_id: str) -> str:
        """Move a file to trash."""
        self.initialize()
        f = self._get_file(file_id)
        if f is None:
            return f"File {file_id} not found."
        f["trashed"] = True
        f["modifiedTime"] = utc_iso_now()
        return file_id

    @log_tool_call
    def restore_file(self, file_id: str) -> str:
        """Restore a file from trash."""
        self.initialize()
        f = self._get_file(file_id)
        if f is None:
            return f"File {file_id} not found."
        f["trashed"] = False
        f["modifiedTime"] = utc_iso_now()
        return file_id

    # ===== New permission features =====

    @log_tool_call
    def get_permission(self, file_id: str, permission_id: str) -> str:
        """Get a specific permission for a file."""
        self.initialize()
        if file_id not in self.database["files"]:
            return f"File {file_id} not found."

        perms = self.database["permissions"].get(file_id, [])
        for perm in perms:
            if perm.get("id") == permission_id:
                return str({
                    "id": perm["id"],
                    "emailAddress": perm["emailAddress"],
                    "role": perm["role"],
                    "type": perm["type"],
                })

        return f"Permission {permission_id} not found for file {file_id}"

    @log_tool_call
    def update_permission(self, file_id: str, permission_id: str, role: str) -> str:
        """Update the role for a specific permission on a file."""
        self.initialize()
        if file_id not in self.database["files"]:
            return f"File {file_id} not found."

        perms = self.database["permissions"].get(file_id, [])
        for perm in perms:
            if perm.get("id") == permission_id:
                perm["role"] = role
                return str({
                    "id": perm["id"],
                    "emailAddress": perm["emailAddress"],
                    "role": perm["role"],
                    "type": perm["type"],
                })

        return f"Permission {permission_id} not found for file {file_id}"

    # ===== Buffer placeholder features =====

    @log_tool_call
    def export_file(self, file_id: str, mime_type: str) -> str:
        """Placeholder for Drive export. Not functional yet and does not return file bytes/buffers."""
        self.initialize()
        if file_id not in self.database["files"]:
            return f"File {file_id} not found."
        return (
            f"Export placeholder for file {file_id} as {mime_type}. "
            "This mock is not functional for buffer/file export yet and does nothing."
        )

    @log_tool_call
    def download_file(self, file_id: str) -> str:
        """Placeholder for Drive download. Not functional yet and does not return file bytes/buffers."""
        self.initialize()
        if file_id not in self.database["files"]:
            return f"File {file_id} not found."
        return (
            f"Download placeholder for file {file_id}. "
            "This mock is not functional for buffer/file download yet and does nothing."
        )

    # ===== New collaboration features =====

    @log_tool_call
    def get_about_info(self) -> str:
        """Get lightweight Google Drive account/about info."""
        self.initialize()
        non_trashed_files = [f for f in self.database["files"].values() if not f.get("trashed")]
        storage_used = sum(int(f.get("size", 0) or 0) for f in non_trashed_files)
        return str({
            "user": {
                "displayName": "Drive User",
                "emailAddress": "user@example.com",
            },
            "storageQuota": {
                "limit": "1073741824",
                "usage": str(storage_used),
            },
            "fileCount": len(non_trashed_files),
        })

    @log_tool_call
    def list_comments(self, file_id: str) -> str:
        """List comments for a file."""
        self.initialize()
        if file_id not in self.database["files"]:
            return "[]"
        self._ensure_file_support_data(file_id)
        return str(self.database["comments"].get(file_id, []))

    @log_tool_call
    def create_comment(self, file_id: str, content: str) -> str:
        """Create a comment on a file."""
        self.initialize()
        if file_id not in self.database["files"]:
            return f"File {file_id} not found."
        self._ensure_file_support_data(file_id)
        comment = {
            "id": self._generate_comment_id(),
            "content": content,
            "createdTime": utc_iso_now(),
            "modifiedTime": utc_iso_now(),
            "author": {
                "displayName": "Drive User",
                "emailAddress": "user@example.com",
            },
        }
        self.database["comments"][file_id].append(comment)
        return str(comment)

    @log_tool_call
    def get_comment(self, file_id: str, comment_id: str) -> str:
        """Get a specific comment on a file."""
        self.initialize()
        if file_id not in self.database["files"]:
            return f"File {file_id} not found."
        self._ensure_file_support_data(file_id)
        for comment in self.database["comments"].get(file_id, []):
            if comment.get("id") == comment_id:
                return str(comment)
        return f"Comment {comment_id} not found for file {file_id}"

    @log_tool_call
    def update_comment(self, file_id: str, comment_id: str, content: str) -> str:
        """Update a specific comment on a file."""
        self.initialize()
        if file_id not in self.database["files"]:
            return f"File {file_id} not found."
        self._ensure_file_support_data(file_id)
        for comment in self.database["comments"].get(file_id, []):
            if comment.get("id") == comment_id:
                comment["content"] = content
                comment["modifiedTime"] = utc_iso_now()
                return str(comment)
        return f"Comment {comment_id} not found for file {file_id}"

    @log_tool_call
    def delete_comment(self, file_id: str, comment_id: str) -> str:
        """Delete a specific comment from a file."""
        self.initialize()
        if file_id not in self.database["files"]:
            return f"File {file_id} not found."
        self._ensure_file_support_data(file_id)
        comments = self.database["comments"].get(file_id, [])
        remaining = [comment for comment in comments if comment.get("id") != comment_id]
        if len(remaining) == len(comments):
            return f"Comment {comment_id} not found for file {file_id}"
        self.database["comments"][file_id] = remaining
        return f"Deleted comment {comment_id} from file {file_id}"

    @log_tool_call
    def list_revisions(self, file_id: str) -> str:
        """List revisions for a file."""
        self.initialize()
        if file_id not in self.database["files"]:
            return "[]"
        self._ensure_file_support_data(file_id)
        return str(self.database["revisions"].get(file_id, []))


# Maps each decorated mock tool to the closest real Google Drive API method name(s).
# Listing/search helpers map to drive.files.list; state changes map to drive.files.update.
# Estimated surface coverage: 27 decorated mock tools / 55 mapped Google Drive API methods ~= 49.1%.
GOOGLE_DRIVE_TOOL_TO_API_METHODS = {
    "list_files": "drive.files.list",
    "upload_file": "drive.files.create",
    "search_files": "drive.files.list",
    "read_file": "drive.files.get",
    "delete_file": "drive.files.delete",
    "create_folder": "drive.files.create",
    "move_file": "drive.files.update",
    "rename_file": "drive.files.update",
    "get_file_metadata": "drive.files.get",
    "share_file": "drive.permissions.create",
    "list_permissions": "drive.permissions.list",
    "remove_permission": "drive.permissions.delete",
    "get_permission": "drive.permissions.get",
    "update_permission": "drive.permissions.update",
    "copy_file": "drive.files.copy",
    "list_folder_contents": "drive.files.list",
    "trash_file": "drive.files.update",
    "restore_file": "drive.files.update",
    "export_file": "drive.files.export",
    "download_file": "drive.files.download",
    "get_about_info": "drive.about.get",
    "list_comments": "drive.comments.list",
    "create_comment": "drive.comments.create",
    "get_comment": "drive.comments.get",
    "update_comment": "drive.comments.update",
    "delete_comment": "drive.comments.delete",
    "list_revisions": "drive.revisions.list",
}
