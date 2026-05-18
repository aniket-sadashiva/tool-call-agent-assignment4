import unittest
import os
import sys
import ast
from pathlib import Path

# Add project root to path when running as script
if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from src.environment.gmail.gmail import Gmail


class TestGmail(unittest.TestCase):
    """Test suite for Gmail mock environment operating on default preset emails."""
    
    def setUp(self):
        """Set up test fixtures before each test method - loads default preset."""
        self.test_email = "user@example.com"
        self.test_db_path = "test_gmail_db.json"
        self.gmail = Gmail(self_email=self.test_email, app_name="test_gmail")
        self.gmail.initialize()
        # Load default preset for all tests
        self.gmail.load_default_preset()
        
        # Store preset message IDs for easy access
        messages_str = self.gmail.list_messages()
        self.preset_message_ids = ast.literal_eval(messages_str) if messages_str != "No messages found." else []
    
    def tearDown(self):
        """Clean up after each test method."""
        # Remove test database file if it exists
        if os.path.exists(self.test_db_path):
            os.remove(self.test_db_path)
        # Also clean up default path
        default_path = f"{self.gmail.app_name}_data.json"
        if os.path.exists(default_path):
            os.remove(default_path)
    
    def test_initialization_with_preset(self):
        """Test that preset emails are loaded correctly."""
        self.assertEqual(self.gmail.self_email, self.test_email)
        self.assertTrue(self.gmail._initialized)
        self.assertIn("messages", self.gmail.database)
        self.assertIn("threads", self.gmail.database)
        self.assertIn("labels", self.gmail.database)
        
        # Verify preset emails were loaded
        self.assertEqual(len(self.preset_message_ids), 10)
        self.assertEqual(self.gmail.database["profile"]["messagesTotal"], 10)
        self.assertEqual(self.gmail.database["profile"]["threadsTotal"], 10)
    
    def test_default_labels(self):
        """Test that default labels are created."""
        labels = self.gmail.list_labels()
        self.assertIn("INBOX", labels)
        self.assertIn("SENT", labels)
        self.assertIn("DRAFT", labels)
        self.assertIn("TRASH", labels)
        self.assertIn("UNREAD", labels)
        self.assertIn("STARRED", labels)
    
    def test_list_messages_with_preset(self):
        """Test listing messages from preset."""
        result = self.gmail.list_messages()
        self.assertNotEqual(result, "No messages found.")
        
        message_list = ast.literal_eval(result)
        self.assertEqual(len(message_list), 10)
        self.assertEqual(set(message_list), set(self.preset_message_ids))
    
    def test_get_message_from_preset(self):
        """Test retrieving preset message details."""
        # Get first preset message
        msg_id = self.preset_message_ids[0]
        result = self.gmail.get_message(msg_id)
        
        # Verify message details are present
        self.assertIn("Subject:", result)
        self.assertIn("From:", result)
        self.assertIn("To:", result)
        self.assertIn("message_text:", result)
        
        # Verify it's one of the preset subjects
        preset_subjects = [
            "Team Meeting Tomorrow at 2 PM",
            "Re: Weekend Plans",
            "Your Netflix subscription renewal",
            "Project Proposal - Urgent Review Needed",
            "Tech Weekly - AI Breakthroughs & Startup News",
            "Security Alert: New Login Detected",
            "Re: Re: Coffee Chat?",
            "Flash Sale: 50% Off Everything - Ends Tonight!",
            "Benefits Enrollment Reminder",
            "Thank you for the presentation!"
        ]
        self.assertTrue(any(subject in result for subject in preset_subjects))
    
    def test_get_nonexistent_message(self):
        """Test getting a message that doesn't exist."""
        result = self.gmail.get_message("nonexistent_id")
        self.assertIn("not found", result)
    
    def test_list_threads_with_preset(self):
        """Test listing threads from preset."""
        result = self.gmail.list_threads()
        self.assertNotEqual(result, "No threads found.")
        
        thread_list = ast.literal_eval(result)
        self.assertEqual(len(thread_list), 10)  # Each preset email is in its own thread
    
    def test_get_thread_from_preset(self):
        """Test retrieving thread details from preset."""
        # Get thread ID from first message
        msg_id = self.preset_message_ids[0]
        message = self.gmail.database["messages"][msg_id]
        thread_id = message["threadId"]
        
        result = self.gmail.get_thread(thread_id)
        self.assertIn(thread_id, result)
        self.assertIn(msg_id, result)
    
    def test_search_messages_in_preset(self):
        """Test searching messages in preset."""
        # Search for "meeting" - should find team meeting email
        result = self.gmail.search_messages("meeting")
        self.assertIn("Search results", result)
        # Verify it found at least one message
        self.assertNotIn("No messages found", result)
        
        # Get the message ID from search results and verify it's the team meeting
        import re
        msg_ids = re.findall(r'msg_\d+', result)
        self.assertGreater(len(msg_ids), 0)
        # Verify the found message is about meetings
        found_msg = self.gmail.get_message(msg_ids[0])
        self.assertIn("meeting", found_msg.lower())
        
        # Search for "Netflix" - should find Netflix email
        result = self.gmail.search_messages("Netflix")
        self.assertNotIn("No messages found", result)
        msg_ids = re.findall(r'msg_\d+', result)
        found_msg = self.gmail.get_message(msg_ids[0])
        self.assertIn("Netflix", found_msg)
        
        # Search for something that doesn't exist
        result = self.gmail.search_messages("nonexistent_query_xyz")
        self.assertIn("No messages found", result)
    
    def test_mark_as_read_on_preset(self):
        """Test marking preset messages as read."""
        # Find an unread message
        unread_msg_id = None
        for msg_id in self.preset_message_ids:
            message = self.gmail.database["messages"][msg_id]
            if "UNREAD" in message["labelIds"]:
                unread_msg_id = msg_id
                break
        
        self.assertIsNotNone(unread_msg_id, "Should have at least one unread message")
        
        # Mark as read
        result = self.gmail.mark_as_read(unread_msg_id)
        self.assertEqual(result, unread_msg_id)
        
        # Verify UNREAD label removed
        message = self.gmail.database["messages"][unread_msg_id]
        self.assertNotIn("UNREAD", message["labelIds"])
    
    def test_mark_as_unread_on_preset(self):
        """Test marking preset messages as unread."""
        # Find a read message (one without UNREAD label)
        read_msg_id = None
        for msg_id in self.preset_message_ids:
            message = self.gmail.database["messages"][msg_id]
            if "UNREAD" not in message["labelIds"]:
                read_msg_id = msg_id
                break
        
        self.assertIsNotNone(read_msg_id, "Should have at least one read message")
        
        # Mark as unread
        result = self.gmail.mark_as_unread(read_msg_id)
        self.assertEqual(result, read_msg_id)
        
        # Verify UNREAD label added
        message = self.gmail.database["messages"][read_msg_id]
        self.assertIn("UNREAD", message["labelIds"])
    
    def test_archive_message_from_preset(self):
        """Test archiving a preset message."""
        msg_id = self.preset_message_ids[0]
        message = self.gmail.database["messages"][msg_id]
        
        # Ensure it has INBOX label
        if "INBOX" not in message["labelIds"]:
            message["labelIds"].append("INBOX")
        
        # Archive it
        result = self.gmail.archive_message(msg_id)
        self.assertEqual(result, msg_id)
        
        # Verify INBOX label removed
        self.assertNotIn("INBOX", message["labelIds"])
    
    def test_star_message_from_preset(self):
        """Test starring a preset message."""
        # Find a message that's not starred
        unstarred_msg_id = None
        for msg_id in self.preset_message_ids:
            message = self.gmail.database["messages"][msg_id]
            if "STARRED" not in message["labelIds"]:
                unstarred_msg_id = msg_id
                break
        
        self.assertIsNotNone(unstarred_msg_id, "Should have at least one unstarred message")
        
        # Star it
        result = self.gmail.star_message(unstarred_msg_id)
        self.assertEqual(result, unstarred_msg_id)
        
        # Verify STARRED label added
        message = self.gmail.database["messages"][unstarred_msg_id]
        self.assertIn("STARRED", message["labelIds"])
    
    def test_unstar_message_from_preset(self):
        """Test unstarring a preset message."""
        # Find the starred message (Project Proposal)
        starred_msg_id = None
        for msg_id in self.preset_message_ids:
            message = self.gmail.database["messages"][msg_id]
            if "STARRED" in message["labelIds"]:
                starred_msg_id = msg_id
                break
        
        self.assertIsNotNone(starred_msg_id, "Should have at least one starred message")
        
        # Unstar it
        result = self.gmail.unstar_message(starred_msg_id)
        self.assertEqual(result, starred_msg_id)
        
        # Verify STARRED label removed
        message = self.gmail.database["messages"][starred_msg_id]
        self.assertNotIn("STARRED", message["labelIds"])
    
    def test_delete_message_from_preset(self):
        """Test deleting a preset message."""
        msg_id = self.preset_message_ids[0]
        
        # Delete it
        result = self.gmail.delete_message(msg_id)
        self.assertIn("deleted", result)
        
        # Verify TRASH label added and INBOX removed
        message = self.gmail.database["messages"][msg_id]
        self.assertIn("TRASH", message["labelIds"])
        self.assertNotIn("INBOX", message["labelIds"])
        
        # Verify profile updated
        self.assertEqual(self.gmail.database["profile"]["messagesTotal"], 10)  # Still 10, just trashed

    def test_trash_message_from_preset(self):
        """Test explicitly moving a preset message to trash."""
        msg_id = self.preset_message_ids[0]
        message = self.gmail.database["messages"][msg_id]
        if "TRASH" in message["labelIds"]:
            message["labelIds"].remove("TRASH")
        if "INBOX" not in message["labelIds"]:
            message["labelIds"].append("INBOX")

        result = self.gmail.trash_message(msg_id)
        self.assertEqual(result, msg_id)
        self.assertIn("TRASH", message["labelIds"])
        self.assertNotIn("INBOX", message["labelIds"])

    def test_untrash_message_from_preset(self):
        """Test restoring a trashed preset message back to inbox."""
        msg_id = self.preset_message_ids[0]
        message = self.gmail.database["messages"][msg_id]
        if "TRASH" not in message["labelIds"]:
            message["labelIds"].append("TRASH")
        if "INBOX" in message["labelIds"]:
            message["labelIds"].remove("INBOX")

        result = self.gmail.untrash_message(msg_id)
        self.assertEqual(result, msg_id)
        self.assertNotIn("TRASH", message["labelIds"])
        self.assertIn("INBOX", message["labelIds"])
    
    def test_create_label_and_move_preset_message(self):
        """Test creating a label and moving a preset message to it."""
        # Create a label
        label_result = self.gmail.create_label("Work")
        label_id = label_result.split("ID: ")[1].rstrip(")")
        
        # Move a message to the label
        msg_id = self.preset_message_ids[0]
        result = self.gmail.move_to_label(msg_id, label_id)
        self.assertIn("moved to label", result)
        
        # Verify label added
        message = self.gmail.database["messages"][msg_id]
        self.assertIn(label_id, message["labelIds"])
    
    def test_list_labels(self):
        """Test listing labels."""
        labels = self.gmail.list_labels()
        self.assertIn("INBOX", labels)
        self.assertIn("SENT", labels)
        self.assertIn("DRAFT", labels)
        self.assertIn("TRASH", labels)
        self.assertIn("UNREAD", labels)
        self.assertIn("STARRED", labels)
        self.assertIn("IMPORTANT", labels)
    
    def test_create_label(self):
        """Test creating a custom label."""
        result = self.gmail.create_label("Personal")
        self.assertIn("Label created", result)
        self.assertIn("Personal", result)
        
        # Verify label exists
        labels = self.gmail.list_labels()
        self.assertIn("Personal", labels)
    
    def test_delete_label(self):
        """Test deleting a custom label."""
        # Create a label
        result = self.gmail.create_label("Temporary")
        label_id = result.split("ID: ")[1].rstrip(")")
        
        # Delete it
        result = self.gmail.delete_label(label_id)
        self.assertIn("deleted", result)
        
        # Verify it's gone
        labels = self.gmail.list_labels()
        self.assertNotIn("Temporary", labels)
    
    def test_cannot_delete_system_label(self):
        """Test that system labels cannot be deleted."""
        result = self.gmail.delete_label("INBOX")
        self.assertIn("Cannot delete system label", result)
    
    def test_rename_label(self):
        """Test renaming a label."""
        # Create a label
        result = self.gmail.create_label("OldName")
        label_id = result.split("ID: ")[1].rstrip(")")
        
        # Rename it
        result = self.gmail.rename_label(label_id, "NewName")
        self.assertIn("renamed", result)
        self.assertIn("NewName", result)
        
        # Verify new name
        label_info = self.gmail.get_label_info(label_id)
        self.assertIn("NewName", label_info)

    def test_patch_label(self):
        """Test partially updating a label."""
        result = self.gmail.create_label("PatchMe")
        label_id = result.split("ID: ")[1].rstrip(")")

        patched = self.gmail.patch_label(label_id, name="PatchedName")
        parsed = ast.literal_eval(patched)
        self.assertEqual(parsed["id"], label_id)
        self.assertEqual(parsed["name"], "PatchedName")
        self.assertEqual(self.gmail.database["labels"][label_id]["name"], "PatchedName")
    
    def test_batch_delete_messages_from_preset(self):
        """Test batch deleting preset messages."""
        # Select first 2 messages
        msg_ids = self.preset_message_ids[:2]
        
        # Batch delete
        result = self.gmail.batch_delete_messages(msg_ids)
        self.assertIn("Deleted 2 messages", result)
        
        # Verify messages are trashed
        for msg_id in msg_ids:
            message = self.gmail.database["messages"][msg_id]
            self.assertIn("TRASH", message["labelIds"])
            self.assertNotIn("INBOX", message["labelIds"])
    
    def test_batch_modify_labels_on_preset(self):
        """Test batch modifying labels on preset messages."""
        # Create a label
        label_result = self.gmail.create_label("Urgent")
        label_id = label_result.split("ID: ")[1].rstrip(")")
        
        # Select first 3 messages
        msg_ids = self.preset_message_ids[:3]
        
        # Batch add label
        result = self.gmail.batch_modify_labels(msg_ids, add_labels=[label_id])
        self.assertIn("Modified labels for 3 messages", result)
        
        # Verify labels added
        for msg_id in msg_ids:
            message = self.gmail.database["messages"][msg_id]
            self.assertIn(label_id, message["labelIds"])
    
    def test_batch_mark_as_read_on_preset(self):
        """Test batch marking preset messages as read."""
        # Find unread messages
        unread_msg_ids = [
            msg_id for msg_id in self.preset_message_ids
            if "UNREAD" in self.gmail.database["messages"][msg_id]["labelIds"]
        ]
        
        self.assertGreater(len(unread_msg_ids), 0, "Should have unread messages")
        
        # Take first 2 unread messages
        msg_ids = unread_msg_ids[:2]
        
        # Batch mark as read
        result = self.gmail.batch_mark_as_read(msg_ids)
        self.assertIn("Marked 2 messages as read", result)
        
        # Verify UNREAD labels removed
        for msg_id in msg_ids:
            message = self.gmail.database["messages"][msg_id]
            self.assertNotIn("UNREAD", message["labelIds"])
    
    def test_search_threads_in_preset(self):
        """Test searching threads in preset."""
        # Search for "meeting" - should find team meeting thread
        result = self.gmail.search_threads("meeting")
        thread_list = ast.literal_eval(result)
        self.assertGreater(len(thread_list), 0)
    
    def test_get_profile(self):
        """Test getting profile information."""
        result = self.gmail.get_profile()
        self.assertIn(self.test_email, result)
        self.assertIn("messagesTotal", result)
        self.assertIn("threadsTotal", result)
        
        # Verify counts match preset
        profile = self.gmail.database["profile"]
        self.assertEqual(profile["messagesTotal"], 10)
        self.assertEqual(profile["threadsTotal"], 10)
    
    def test_get_quota(self):
        """Test getting quota information."""
        result = self.gmail.get_quota()
        self.assertIn("Gmail API does not expose storage quota", result)
    
    def test_history_list(self):
        """Test listing history."""
        # Get history since start
        result = self.gmail.history_list("0")
        self.assertIsNotNone(result)
        # Should have history entries from preset loading
    
    def test_send_new_message(self):
        """Test sending a new message (in addition to preset)."""
        initial_count = len(self.preset_message_ids)
        
        # Send a new message
        msg_id = self.gmail.send_message(
            to="recipient@example.com",
            subject="New Test Message",
            message_text="This is a new message sent during testing"
        )
        
        # Verify message was added
        messages_str = self.gmail.list_messages()
        message_list = ast.literal_eval(messages_str)
        self.assertEqual(len(message_list), initial_count + 1)
        self.assertIn(msg_id, message_list)
        
        # Verify profile updated
        self.assertEqual(self.gmail.database["profile"]["messagesTotal"], initial_count + 1)
    
    def test_create_draft(self):
        """Test creating a draft."""
        draft_id = self.gmail.create_draft(
            to="recipient@example.com",
            subject="Draft Subject",
            message_text="Draft body"
        )
        
        self.assertIsNotNone(draft_id)
        self.assertIn(draft_id, self.gmail.database["drafts"])
        
        draft = self.gmail.database["drafts"][draft_id]
        self.assertIn("DRAFT", draft["message"]["labelIds"])
    
    def test_list_drafts(self):
        """Test listing drafts."""
        # Initially no drafts
        result = self.gmail.list_drafts()
        self.assertEqual(result, "No drafts found.")
        
        # Create a draft
        draft_id = self.gmail.create_draft("recipient@example.com", "Subject", "Body")
        
        # Now should have one draft
        result = self.gmail.list_drafts()
        self.assertIn(draft_id, result)

    def test_get_draft(self):
        """Test retrieving a specific draft."""
        draft_id = self.gmail.create_draft(
            to="recipient@example.com",
            subject="Draft Subject",
            message_text="Draft body"
        )

        result = self.gmail.get_draft(draft_id)
        parsed = ast.literal_eval(result)
        self.assertEqual(parsed["id"], draft_id)
        self.assertEqual(parsed["message"]["subject"], "Draft Subject")
        self.assertEqual(parsed["message"]["message_text"], "Draft body")
        self.assertIn("DRAFT", parsed["message"]["labelIds"])
    
    def test_send_draft(self):
        """Test sending a draft."""
        draft_id = self.gmail.create_draft(
            to="recipient@example.com",
            subject="Draft Subject",
            message_text="Draft body"
        )
        
        initial_message_count = len(self.preset_message_ids)
        
        # Send the draft
        msg_id = self.gmail.send_draft(draft_id)
        self.assertIsNotNone(msg_id)
        
        # Verify draft removed from drafts
        self.assertNotIn(draft_id, self.gmail.database["drafts"])
        
        # Verify message has SENT label
        message = self.gmail.database["messages"][msg_id]
        self.assertIn("SENT", message["labelIds"])
        self.assertNotIn("DRAFT", message["labelIds"])
        
        # Verify message count increased
        messages_str = self.gmail.list_messages()
        message_list = ast.literal_eval(messages_str)
        self.assertEqual(len(message_list), initial_message_count + 1)
    
    def test_delete_draft(self):
        """Test deleting a draft."""
        draft_id = self.gmail.create_draft("recipient@example.com", "Subject", "Body")
        
        # Delete it
        result = self.gmail.delete_draft(draft_id)
        self.assertEqual(result, draft_id)
        
        # Verify draft removed
        self.assertNotIn(draft_id, self.gmail.database["drafts"])
    
    def test_save_and_load_data_with_preset(self):
        """Test saving and loading data with preset emails."""
        # Modify a message
        msg_id = self.preset_message_ids[0]
        self.gmail.star_message(msg_id)
        
        # Save data
        self.gmail.save_data(self.test_db_path)
        self.assertTrue(os.path.exists(self.test_db_path))
        
        # Create new instance and load data
        new_gmail = Gmail(self_email=self.test_email, app_name="test_gmail")
        new_gmail.load_data(self.test_db_path)
        new_gmail.initialize()
        
        # Verify data loaded
        self.assertIn(msg_id, new_gmail.database["messages"])
        
        # Verify modification persisted
        message = new_gmail.database["messages"][msg_id]
        self.assertIn("STARRED", message["labelIds"])
        
        # Verify messages can be retrieved
        result = new_gmail.get_message(msg_id)
        self.assertIsNotNone(result)
    
    def test_reset(self):
        """Test resetting the environment."""
        # Verify preset emails exist
        self.assertEqual(len(self.preset_message_ids), 10)
        
        # Reset
        self.gmail.reset()
        
        # Verify reset
        messages_str = self.gmail.list_messages()
        self.assertEqual(messages_str, "No messages found.")
        self.assertEqual(len(self.gmail.database["messages"]), 0)
        self.assertEqual(len(self.gmail.database["drafts"]), 0)
        
        # Default labels should still exist
        labels = self.gmail.list_labels()
        self.assertIn("INBOX", labels)
    
    def test_preset_message_labels(self):
        """Test that preset messages have correct labels."""
        # Check that we have unread messages
        unread_count = sum(
            1 for msg_id in self.preset_message_ids
            if "UNREAD" in self.gmail.database["messages"][msg_id]["labelIds"]
        )
        self.assertGreater(unread_count, 0)
        
        # Check that we have read messages
        read_count = sum(
            1 for msg_id in self.preset_message_ids
            if "UNREAD" not in self.gmail.database["messages"][msg_id]["labelIds"]
        )
        self.assertGreater(read_count, 0)
        
        # Check for starred message
        starred_count = sum(
            1 for msg_id in self.preset_message_ids
            if "STARRED" in self.gmail.database["messages"][msg_id]["labelIds"]
        )
        self.assertGreater(starred_count, 0)
        
        # Check for important message
        important_count = sum(
            1 for msg_id in self.preset_message_ids
            if "IMPORTANT" in self.gmail.database["messages"][msg_id]["labelIds"]
        )
        self.assertGreater(important_count, 0)
    
    def test_preset_message_content(self):
        """Test that preset messages have expected content."""
        # Find the Project Proposal message (should be starred and important)
        for msg_id in self.preset_message_ids:
            message = self.gmail.database["messages"][msg_id]
            headers = message["payload"]["headers"]
            subject = next((h['value'] for h in headers if h['name'].lower() == 'subject'), '')
            
            if "Project Proposal" in subject:
                # Verify it has expected labels
                self.assertIn("STARRED", message["labelIds"])
                self.assertIn("IMPORTANT", message["labelIds"])
                self.assertIn("UNREAD", message["labelIds"])
                
                # Verify sender
                sender = next((h['value'] for h in headers if h['name'].lower() == 'from'), '')
                self.assertIn("alex.martinez", sender)
                break
        else:
            self.fail("Project Proposal message not found in preset")


if __name__ == '__main__':
    unittest.main()
