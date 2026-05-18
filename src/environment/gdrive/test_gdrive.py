import unittest
import os
import re
import tempfile
from pathlib import Path

# Add project root to path when running as script
if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    if str(project_root) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(project_root))

from src.environment.gdrive.gdrive import GDrive, FOLDER_MIME_TYPE


class TestGDrive(unittest.TestCase):
    """Test suite for GDrive mock environment operating on default preset."""

    def setUp(self):
        """Set up test fixtures before each test method - loads default preset."""
        self.test_db_path = "test_gdrive_db.json"
        self.gdrive = GDrive(app_name="test_gdrive")
        self.gdrive.initialize()
        self.gdrive.load_default_preset()

        # Collect preset ids by name for easy access
        self._name_to_id = {}
        for fid, f in self.gdrive.database["files"].items():
            self._name_to_id[f["name"]] = fid

    def tearDown(self):
        """Clean up after each test method."""
        if os.path.exists(self.test_db_path):
            os.remove(self.test_db_path)
        default_path = f"{self.gdrive.app_name}_data.json"
        if os.path.exists(default_path):
            os.remove(default_path)

    def _id_for(self, name: str):
        return self._name_to_id.get(name)

    def test_initialization_with_preset(self):
        """Test that preset files and folders are loaded correctly."""
        self.assertTrue(self.gdrive._initialized)
        self.assertIn("files", self.gdrive.database)
        self.assertIn("permissions", self.gdrive.database)
        self.assertGreater(len(self.gdrive.database["files"]), 0)
        # Default preset has Work, Personal, Projects, etc.
        self.assertIn("Work", self._name_to_id)
        self.assertIn("Personal", self._name_to_id)
        self.assertIn("Projects", self._name_to_id)
        self.assertIn("README.md", self._name_to_id)

    def test_list_files_with_preset(self):
        """Test listing files from preset (root, up to 10)."""
        result = self.gdrive.list_files()
        self.assertNotEqual(result, "No files found.")
        lines = result.strip().split("\n")
        self.assertGreater(len(lines), 0)
        self.assertLessEqual(len(lines), 10)
        # Should include Work and Personal
        self.assertTrue(any("Work" in line for line in lines))
        self.assertTrue(any("Personal" in line for line in lines))

    def test_list_folder_contents_work(self):
        """Test listing contents of Work folder."""
        work_id = self._id_for("Work")
        self.assertIsNotNone(work_id)
        result = self.gdrive.list_folder_contents(work_id)
        self.assertNotEqual(result, "No files found in folder.")
        self.assertIn("Projects", result)
        self.assertIn("Archive", result)
        self.assertIn("Q4 Report", result)
        self.assertIn("Meeting Notes", result)
        self.assertIn("Shared with team", result)

    def test_list_folder_contents_projects(self):
        """Test listing contents of Projects folder (nested under Work)."""
        projects_id = self._id_for("Projects")
        self.assertIsNotNone(projects_id)
        result = self.gdrive.list_folder_contents(projects_id)
        self.assertIn("README.md", result)
        self.assertIn("requirements.txt", result)

    def test_list_folder_contents_nonexistent(self):
        """Test listing folder that does not exist."""
        result = self.gdrive.list_folder_contents("nonexistent_id")
        self.assertEqual(result, "No files found in folder.")

    def test_search_files(self):
        """Test searching files by name."""
        result = self.gdrive.search_files("Report")
        self.assertIn("Q4 Report", result)
        result = self.gdrive.search_files("README")
        self.assertIn("README.md", result)
        result = self.gdrive.search_files("nonexistent_xyz_123")
        self.assertEqual(result, "No matching files found.")

    def test_get_file_metadata(self):
        """Test retrieving file metadata from preset."""
        readme_id = self._id_for("README.md")
        self.assertIsNotNone(readme_id)
        result = self.gdrive.get_file_metadata(readme_id)
        self.assertIn("README.md", result)
        self.assertIn("id", result)
        self.assertIn("mimeType", result)
        self.assertIn("webViewLink", result)

    def test_get_file_metadata_nonexistent(self):
        """Test metadata for nonexistent file."""
        result = self.gdrive.get_file_metadata("nonexistent_id")
        self.assertIn("not found", result)

    def test_upload_file(self):
        """Test uploading a file (creates new entry)."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("test content")
            path = f.name
        try:
            result = self.gdrive.upload_file(path, "uploaded_test.txt")
            self.assertIn("Uploaded file with ID:", result)
            file_id = result.split("ID: ")[1].strip()
            self.assertIn(file_id, self.gdrive.database["files"])
            meta = self.gdrive.get_file_metadata(file_id)
            self.assertIn("uploaded_test.txt", meta)
        finally:
            os.unlink(path)

    def test_read_file(self):
        """Test reading file contents directly."""
        readme_id = self._id_for("README.md")
        self.assertIsNotNone(readme_id)
        result = self.gdrive.read_file(readme_id)
        self.assertIn("Project Repo", result)

    def test_read_file_nonexistent(self):
        """Test reading a nonexistent file."""
        result = self.gdrive.read_file("nonexistent_id")
        self.assertIn("not found", result)

    def test_create_folder_root(self):
        """Test creating a folder at root."""
        result = self.gdrive.create_folder("NewRootFolder")
        self.assertIsInstance(result, str)
        self.assertIn(result, self.gdrive.database["files"])
        self.assertEqual(self.gdrive.database["files"][result]["name"], "NewRootFolder")
        self.assertEqual(self.gdrive.database["files"][result]["mimeType"], FOLDER_MIME_TYPE)

    def test_create_folder_with_parent(self):
        """Test creating a folder under Work."""
        work_id = self._id_for("Work")
        self.assertIsNotNone(work_id)
        result = self.gdrive.create_folder("SubfolderUnderWork", parent_id=work_id)
        self.assertIn(result, self.gdrive.database["files"])
        self.assertEqual(self.gdrive.database["files"][result]["parents"], [work_id])

    def test_create_folder_nonexistent_parent(self):
        """Test creating folder with invalid parent."""
        result = self.gdrive.create_folder("Orphan", parent_id="nonexistent_parent")
        self.assertIn("not found", result)

    def test_move_file(self):
        """Test moving a file to another folder."""
        readme_id = self._id_for("README.md")
        archive_id = self._id_for("Archive")
        self.assertIsNotNone(readme_id)
        self.assertIsNotNone(archive_id)
        result = self.gdrive.move_file(readme_id, archive_id)
        self.assertIn("Moved file", result)
        self.assertEqual(self.gdrive.database["files"][readme_id]["parents"], [archive_id])

    def test_move_file_nonexistent(self):
        """Test moving nonexistent file."""
        archive_id = self._id_for("Archive")
        result = self.gdrive.move_file("nonexistent_id", archive_id)
        self.assertIn("not found", result)

    def test_rename_file(self):
        """Test renaming a file."""
        readme_id = self._id_for("README.md")
        result = self.gdrive.rename_file(readme_id, "README_renamed.md")
        self.assertIn("Renamed file to", result)
        self.assertIn("README_renamed", result)
        self.assertEqual(self.gdrive.database["files"][readme_id]["name"], "README_renamed.md")

    def test_rename_file_nonexistent(self):
        """Test renaming nonexistent file."""
        result = self.gdrive.rename_file("nonexistent_id", "new_name")
        self.assertIn("not found", result)

    def test_copy_file(self):
        """Test copying a file."""
        readme_id = self._id_for("README.md")
        result = self.gdrive.copy_file(readme_id)
        self.assertIn("Copied file", result)
        copy_id = re.search(r"to (file_\d+)", result)
        self.assertIsNotNone(copy_id)
        copy_id = copy_id.group(1)
        self.assertIn(copy_id, self.gdrive.database["files"])
        self.assertIn("(copy)", self.gdrive.database["files"][copy_id]["name"])

    def test_copy_file_with_new_name(self):
        """Test copying a file with custom name."""
        readme_id = self._id_for("README.md")
        result = self.gdrive.copy_file(readme_id, new_name="README_copy.md")
        self.assertIn("Copied file", result)
        copy_id = re.search(r"to (file_\d+)", result)
        self.assertIsNotNone(copy_id)
        self.assertEqual(self.gdrive.database["files"][copy_id.group(1)]["name"], "README_copy.md")

    def test_trash_and_restore_file(self):
        """Test trashing and restoring a file."""
        readme_id = self._id_for("README.md")
        result = self.gdrive.trash_file(readme_id)
        self.assertEqual(result, readme_id)
        self.assertTrue(self.gdrive.database["files"][readme_id]["trashed"])
        result = self.gdrive.restore_file(readme_id)
        self.assertEqual(result, readme_id)
        self.assertFalse(self.gdrive.database["files"][readme_id]["trashed"])

    def test_trashed_file_not_in_list(self):
        """Test that trashed file does not appear in list_files."""
        readme_id = self._id_for("README.md")
        self.gdrive.trash_file(readme_id)
        result = self.gdrive.list_files()
        self.assertNotIn("README.md", result)

    def test_delete_file(self):
        """Test permanently deleting a file."""
        # Create a file to delete
        fid = self.gdrive.create_folder("ToDeleteFolder")
        count_before = len(self.gdrive.database["files"])
        result = self.gdrive.delete_file(fid)
        self.assertIn("deleted successfully", result)
        self.assertNotIn(fid, self.gdrive.database["files"])
        self.assertEqual(len(self.gdrive.database["files"]), count_before - 1)

    def test_delete_file_nonexistent(self):
        """Test deleting nonexistent file."""
        result = self.gdrive.delete_file("nonexistent_id")
        self.assertIn("not found", result)

    def test_share_file_and_list_permissions(self):
        """Test sharing a file and listing permissions."""
        readme_id = self._id_for("README.md")
        result = self.gdrive.share_file(readme_id, "colleague@example.com", role="writer")
        self.assertIn("Shared file", result)
        self.assertIn("colleague@example.com", result)
        perms_str = self.gdrive.list_permissions(readme_id)
        self.assertIn("colleague@example.com", perms_str)
        self.assertIn("writer", perms_str)

    def test_remove_permission(self):
        """Test removing a permission."""
        readme_id = self._id_for("README.md")
        self.gdrive.share_file(readme_id, "remove_me@example.com", role="reader")
        perms = self.gdrive.database["permissions"][readme_id]
        perm_id = perms[-1]["id"]
        result = self.gdrive.remove_permission(readme_id, perm_id)
        self.assertIn("Removed permission", result)

    def test_get_permission(self):
        """Test retrieving a specific permission on a file."""
        readme_id = self._id_for("README.md")
        self.gdrive.share_file(readme_id, "viewer@example.com", role="reader")
        perm_id = self.gdrive.database["permissions"][readme_id][-1]["id"]

        result = self.gdrive.get_permission(readme_id, perm_id)
        self.assertIn(perm_id, result)
        self.assertIn("viewer@example.com", result)
        self.assertIn("reader", result)

    def test_update_permission(self):
        """Test updating a specific permission role on a file."""
        readme_id = self._id_for("README.md")
        self.gdrive.share_file(readme_id, "editor@example.com", role="reader")
        perm_id = self.gdrive.database["permissions"][readme_id][-1]["id"]

        result = self.gdrive.update_permission(readme_id, perm_id, "writer")
        self.assertIn(perm_id, result)
        self.assertIn("editor@example.com", result)
        self.assertIn("writer", result)
        self.assertEqual(self.gdrive.database["permissions"][readme_id][-1]["role"], "writer")

    def test_load_preset_files_inline(self):
        """Test loading preset from dict (inline data)."""
        g = GDrive(app_name="test_inline")
        g.initialize()
        g.load_preset_files({
            "data": [
                {"name": "InlineFolder", "type": "folder"},
                {"name": "inline.txt", "type": "file", "parent_name": "InlineFolder", "content": "hello"},
            ]
        })
        self.assertIn("files", g.database)
        names = [f["name"] for f in g.database["files"].values()]
        self.assertIn("InlineFolder", names)
        self.assertIn("inline.txt", names)
        result = g.search_files("inline")
        self.assertIn("inline.txt", result)

    def test_initialize_with_preset_data(self):
        """Test initializing with preset in one call."""
        g = GDrive(app_name="test_init_preset")
        g.initialize(preset_data={
            "data": [
                {"name": "A", "type": "folder"},
                {"name": "b.txt", "type": "file", "content": "x"},
            ]
        })
        self.assertIn("A", [f["name"] for f in g.database["files"].values()])
        self.assertIn("b.txt", [f["name"] for f in g.database["files"].values()])

    def test_load_default_preset_file_not_found(self):
        """Test load_default_preset with missing file raises."""
        g = GDrive(app_name="test_missing")
        g.initialize()
        with self.assertRaises(FileNotFoundError):
            g.load_default_preset(preset_file="/nonexistent/path/preset.yaml")

    def test_save_and_load_data(self):
        """Test saving and loading database to JSON (minimal db without binary content)."""
        # Use a fresh env with only folders so database is JSON-serializable (no bytes content)
        g = GDrive(app_name="test_gdrive")
        g.initialize(preset_data={"data": [
            {"name": "FolderA", "type": "folder"},
            {"name": "FolderB", "type": "folder"},
        ]})
        g.create_folder("SavedFolder")
        g.save_data(self.test_db_path)
        self.assertTrue(os.path.exists(self.test_db_path))

        g2 = GDrive(app_name="test_gdrive")
        g2.load_data(self.test_db_path)
        g2.initialize()
        self.assertIn("files", g2.database)
        names = [f["name"] for f in g2.database["files"].values()]
        self.assertIn("SavedFolder", names)
        self.assertIn("FolderA", names)
        self.assertIn("FolderB", names)

    def test_reset(self):
        """Test resetting the environment."""
        self.assertGreater(len(self.gdrive.database["files"]), 0)
        self.gdrive.reset()
        self.assertEqual(len(self.gdrive.database["files"]), 0)
        self.assertEqual(len(self.gdrive.database["permissions"]), 0)
        result = self.gdrive.list_files()
        self.assertEqual(result, "No files found.")

    def test_tool_call_log(self):
        """Test that tool calls are logged."""
        self.gdrive.list_files()
        self.gdrive.search_files("Report")
        self.assertGreater(len(self.gdrive.tool_call_log), 0)
        names = [entry["name"] for entry in self.gdrive.tool_call_log]
        self.assertIn("list_files", names)
        self.assertIn("search_files", names)

    def test_preset_file_content(self):
        """Test that preset file content is stored and downloadable."""
        readme_id = self._id_for("README.md")
        self.assertIsNotNone(readme_id)
        f = self.gdrive.database["files"][readme_id]
        content = f.get("content", b"")
        self.assertIsInstance(content, bytes)
        self.assertIn(b"Project Repo", content)

    def test_list_permissions_empty(self):
        """Test list_permissions on file with no shares."""
        readme_id = self._id_for("README.md")
        result = self.gdrive.list_permissions(readme_id)
        self.assertEqual(result, "[]")

    def test_copy_file_trashed_fails(self):
        """Test that copying a trashed file returns error."""
        readme_id = self._id_for("README.md")
        self.gdrive.trash_file(readme_id)
        result = self.gdrive.copy_file(readme_id)
        self.assertIn("trash", result)

    def test_get_about_info(self):
        """Test lightweight Drive about info."""
        result = self.gdrive.get_about_info()
        self.assertIn("storageQuota", result)
        self.assertIn("fileCount", result)
        self.assertIn("user@example.com", result)

    def test_create_and_list_comments(self):
        """Test creating and listing comments on a file."""
        readme_id = self._id_for("README.md")
        created = self.gdrive.create_comment(readme_id, "Please update this section.")
        self.assertIn("Please update this section.", created)
        comments = self.gdrive.list_comments(readme_id)
        self.assertIn("Please update this section.", comments)
        self.assertIn("comment_", comments)

    def test_get_comment(self):
        """Test retrieving a specific comment on a file."""
        readme_id = self._id_for("README.md")
        created = self.gdrive.create_comment(readme_id, "Review this paragraph.")
        comment_id = re.search(r"comment_\d+", created).group(0)
        result = self.gdrive.get_comment(readme_id, comment_id)
        self.assertIn(comment_id, result)
        self.assertIn("Review this paragraph.", result)

    def test_update_comment(self):
        """Test updating a specific comment on a file."""
        readme_id = self._id_for("README.md")
        created = self.gdrive.create_comment(readme_id, "Old comment.")
        comment_id = re.search(r"comment_\d+", created).group(0)
        result = self.gdrive.update_comment(readme_id, comment_id, "Updated comment.")
        self.assertIn(comment_id, result)
        self.assertIn("Updated comment.", result)
        comments = self.gdrive.list_comments(readme_id)
        self.assertIn("Updated comment.", comments)

    def test_delete_comment(self):
        """Test deleting a specific comment on a file."""
        readme_id = self._id_for("README.md")
        created = self.gdrive.create_comment(readme_id, "Delete this comment.")
        comment_id = re.search(r"comment_\d+", created).group(0)
        result = self.gdrive.delete_comment(readme_id, comment_id)
        self.assertIn("Deleted comment", result)
        comments = self.gdrive.list_comments(readme_id)
        self.assertNotIn(comment_id, comments)

    def test_list_revisions(self):
        """Test listing revisions for a file."""
        readme_id = self._id_for("README.md")
        result = self.gdrive.list_revisions(readme_id)
        self.assertIn("rev_", result)
        self.assertIn("modifiedTime", result)


if __name__ == "__main__":
    unittest.main()
