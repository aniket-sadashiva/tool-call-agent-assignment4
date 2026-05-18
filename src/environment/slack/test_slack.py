"""
Test suite for Slack mock environment.
Verifies behavior matches the Slack MCP server implementation.
"""
import unittest
import os
import sys
import ast
from pathlib import Path

if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from src.environment.slack.slack import Slack


class TestSlack(unittest.TestCase):
    """Test suite for Slack mock environment with default preset."""

    def setUp(self):
        """Set up test fixtures - load default preset."""
        self.test_user_id = "U00000001"
        self.test_user_name = "user"
        self.test_db_path = "test_slack_db.json"
        self.slack = Slack(
            self_user_id=self.test_user_id,
            self_user_name=self.test_user_name,
            app_name="test_slack",
        )
        self.slack.initialize()
        self.slack.load_default_preset()

    def tearDown(self):
        """Clean up after each test method."""
        if os.path.exists(self.test_db_path):
            os.remove(self.test_db_path)
        default_path = f"{self.slack.app_name}_data.json"
        if os.path.exists(default_path):
            os.remove(default_path)

    # --- send_message (MCP: returns str with ok, channel, ts, text or "Channel 'X' not found") ---
    def test_send_message_success(self):
        """send_message returns dict-like str with ok, channel, ts, text."""
        result = self.slack.send_message("general", "Hello world")
        self.assertIn("'ok': True", result)
        self.assertIn("'text': 'Hello world'", result)
        self.assertIn("'channel'", result)
        self.assertIn("'ts'", result)

    def test_send_message_channel_not_found(self):
        """send_message returns 'Channel X not found' for unknown channel."""
        result = self.slack.send_message("nonexistent", "Hi")
        self.assertEqual(result, "Channel 'nonexistent' not found")

    def test_send_message_by_channel_id(self):
        """send_message accepts channel ID (e.g. C00000001) as well as name."""
        # Get a channel id from existing channel
        channel_name = "general"
        channel_id = self.slack._get_channel_id_by_name(channel_name)
        self.assertIsNotNone(channel_id)
        result = self.slack.send_message(channel_id, "By ID")
        self.assertIn("'ok': True", result)

    # --- list_channels (MCP: newline-joined channel names or "No channels found.") ---
    def test_list_channels_with_preset(self):
        """list_channels returns newline-separated channel names."""
        result = self.slack.list_channels()
        self.assertNotEqual(result, "No channels found.")
        names = result.split("\n")
        self.assertIn("general", names)
        self.assertIn("random", names)
        self.assertIn("engineering", names)
        self.assertIn("announcements", names)

    def test_list_channels_empty(self):
        """list_channels returns 'No channels found.' when no channels."""
        self.slack.reset()
        self.slack.initialize()
        result = self.slack.list_channels()
        self.assertEqual(result, "No channels found.")

    # --- invite_to_channel (MCP: "User X invited to Y" or channel/user not found) ---
    def test_invite_to_channel_success(self):
        """invite_to_channel returns 'User X invited to channel_name'."""
        result = self.slack.invite_to_channel("general", "U00000003")
        self.assertEqual(result, "User U00000003 invited to general")
        ch = self.slack.database["channels"][self.slack._get_channel_id_by_name("general")]
        self.assertIn("U00000003", ch.get("members", []))

    def test_invite_to_channel_channel_not_found(self):
        """invite_to_channel returns channel not found."""
        result = self.slack.invite_to_channel("nope", "U00000002")
        self.assertEqual(result, "Channel 'nope' not found")

    def test_invite_to_channel_user_not_found(self):
        """invite_to_channel returns user not found."""
        result = self.slack.invite_to_channel("general", "U99999999")
        self.assertEqual(result, "User 'U99999999' not found")

    def test_invite_to_channel_already_in_channel(self):
        """invite_to_channel returns 'already in' when user is already a member."""
        # general preset has members ["U00000001"]; invite alice (U00000002) first
        self.slack.invite_to_channel("general", "U00000002")
        result = self.slack.invite_to_channel("general", "U00000002")
        self.assertIn("already in", result)
        self.assertIn("general", result)
        ch = self.slack.database["channels"][self.slack._get_channel_id_by_name("general")]
        self.assertEqual(ch["members"].count("U00000002"), 1)

    def test_get_channel_members_after_invite(self):
        """get_channel_members reflects new member after invite."""
        result_before = self.slack.get_channel_members("random")
        members_before = ast.literal_eval(result_before)
        self.slack.invite_to_channel("random", "U00000004")
        result_after = self.slack.get_channel_members("random")
        members_after = ast.literal_eval(result_after)
        self.assertIn("U00000004", members_after)
        self.assertEqual(len(members_after), len(members_before) + 1)

    def test_channel_members_tied_to_channel(self):
        """Member lists are per-channel; inviting to one channel does not add to another."""
        gen_before = ast.literal_eval(self.slack.get_channel_members("general"))
        self.slack.invite_to_channel("general", "U00000004")
        gen_after = ast.literal_eval(self.slack.get_channel_members("general"))
        random_after = ast.literal_eval(self.slack.get_channel_members("random"))
        self.assertIn("U00000004", gen_after)
        self.assertNotIn("U00000004", random_after)
        self.assertEqual(len(gen_after), len(gen_before) + 1)

    # --- archive_channel (MCP: "Channel X archived" or not found) ---
    def test_archive_channel_success(self):
        """archive_channel returns 'Channel X archived' and sets is_archived."""
        result = self.slack.archive_channel("random")
        self.assertEqual(result, "Channel random archived")
        cid = self.slack._get_channel_id_by_name("random")
        self.assertTrue(self.slack.database["channels"][cid].get("is_archived"))

    def test_archive_channel_not_found(self):
        """archive_channel returns channel not found."""
        result = self.slack.archive_channel("nope")
        self.assertEqual(result, "Channel 'nope' not found")

    # --- get_channel_members (MCP: str(members list) or not found) ---
    def test_get_channel_members_success(self):
        """get_channel_members returns string of member list."""
        result = self.slack.get_channel_members("engineering")
        self.assertIn("U00000001", result)
        self.assertIn("U00000002", result)

    def test_get_channel_members_not_found(self):
        """get_channel_members returns channel not found."""
        result = self.slack.get_channel_members("nope")
        self.assertEqual(result, "Channel 'nope' not found")

    # --- get_channel_history (MCP: list of message texts, recent first, limit; or not found) ---
    def test_get_channel_history_success(self):
        """get_channel_history returns list of message texts (str), most recent first."""
        result = self.slack.get_channel_history("general", limit=10)
        parsed = ast.literal_eval(result)
        self.assertIsInstance(parsed, list)
        self.assertGreater(len(parsed), 0)
        self.assertTrue(all(isinstance(t, str) for t in parsed))

    def test_get_channel_history_respects_limit(self):
        """get_channel_history respects limit parameter."""
        result = self.slack.get_channel_history("general", limit=2)
        parsed = ast.literal_eval(result)
        self.assertLessEqual(len(parsed), 2)

    def test_get_channel_history_not_found(self):
        """get_channel_history returns channel not found."""
        result = self.slack.get_channel_history("nope")
        self.assertEqual(result, "Channel 'nope' not found")

    # --- add_reaction (MCP: "Added :emoji: to message ts" or not found) ---
    def test_add_reaction_success(self):
        """add_reaction returns 'Added :emoji: to message ts'."""
        # Ensure there is a message in general
        send_result = self.slack.send_message("general", "React to this")
        # Parse ts from result (e.g. "'ts': '1234567890.000000'")
        ts = None
        for part in send_result.split(","):
            if "'ts'" in part:
                ts = part.split(":")[-1].strip().strip("'")
                break
        self.assertIsNotNone(ts)
        result = self.slack.add_reaction("general", ts, "thumbsup")
        self.assertEqual(result, f"Added :thumbsup: to message {ts}")

    def test_add_reaction_channel_not_found(self):
        """add_reaction returns channel not found."""
        result = self.slack.add_reaction("nope", "123.0", "smile")
        self.assertEqual(result, "Channel 'nope' not found")

    def test_add_reaction_message_not_found(self):
        """add_reaction returns message not found for bad timestamp."""
        result = self.slack.add_reaction("general", "9999999999999.000000", "smile")
        self.assertIn("not found", result)

    # --- pin_message (MCP: "Message ts pinned in channel" or not found) ---
    def test_pin_message_success(self):
        """pin_message returns 'Message ts pinned in channel'."""
        send_result = self.slack.send_message("general", "Pin this")
        ts = None
        for part in send_result.split(","):
            if "'ts'" in part:
                ts = part.split(":")[-1].strip().strip("'")
                break
        self.assertIsNotNone(ts)
        result = self.slack.pin_message("general", ts)
        self.assertEqual(result, f"Message {ts} pinned in general")

    def test_pin_message_channel_not_found(self):
        """pin_message returns channel not found."""
        result = self.slack.pin_message("nope", "123.0")
        self.assertEqual(result, "Channel 'nope' not found")

    # --- list_users (MCP: list of {id, name, real_name} excluding bots) ---
    def test_list_users_excludes_bots(self):
        """list_users returns list of users, no bots."""
        result = self.slack.list_users()
        parsed = ast.literal_eval(result)
        self.assertIsInstance(parsed, list)
        for u in parsed:
            self.assertIn("id", u)
            self.assertIn("name", u)
            self.assertIn("real_name", u)
        # Preset has 4 users, all non-bot
        self.assertGreaterEqual(len(parsed), 4)

    def test_list_users_includes_preset_users(self):
        """list_users includes preset user names."""
        result = self.slack.list_users()
        self.assertIn("alice", result)
        self.assertIn("bob", result)
        self.assertIn("user", result)

    # --- get_user_info (MCP: user dict or "User 'X' not found") ---
    def test_get_user_info_success(self):
        """get_user_info returns user dict as string."""
        result = self.slack.get_user_info("U00000002")
        self.assertIn("alice", result)
        self.assertIn("Alice Smith", result)

    def test_get_user_info_not_found(self):
        """get_user_info returns user not found."""
        result = self.slack.get_user_info("U99999999")
        self.assertEqual(result, "User 'U99999999' not found")

    # --- list_dm / send_dm ---
    def test_send_dm_creates_channel_and_delivers(self):
        """send_dm creates a DM channel and delivers the message."""
        result = self.slack.send_dm("alice", "Hello Alice!")
        self.assertIn("'ok': True", result)
        self.assertIn("Hello Alice!", result)

    def test_send_dm_reuses_existing_channel(self):
        """send_dm reuses existing DM channel on second call."""
        r1 = self.slack.send_dm("alice", "first")
        r2 = self.slack.send_dm("alice", "second")
        import ast
        ch1 = ast.literal_eval(r1)["channel"]
        ch2 = ast.literal_eval(r2)["channel"]
        self.assertEqual(ch1, ch2)

    def test_send_dm_accepts_case_insensitive_username(self):
        """send_dm accepts username input with different casing."""
        result = self.slack.send_dm("Alice", "Hello with casing!")
        self.assertIn("'ok': True", result)
        self.assertIn("Hello with casing!", result)

    def test_send_dm_accepts_at_prefixed_username(self):
        """send_dm accepts Slack-style @username input."""
        result = self.slack.send_dm("@Alice", "Hello with at-sign!")
        self.assertIn("'ok': True", result)
        self.assertIn("Hello with at-sign!", result)

    def test_send_dm_user_not_found(self):
        """send_dm returns user not found for unknown username."""
        result = self.slack.send_dm("nonexistent", "hi")
        self.assertEqual(result, "User 'nonexistent' not found")

    def test_list_dm_shows_messages(self):
        """list_dm returns messages after send_dm."""
        self.slack.send_dm("alice", "Hey there")
        result = self.slack.list_dm("alice")
        self.assertIn("Hey there", result)
        self.assertIn("user", result)  # sender username

    def test_list_dm_no_conversation(self):
        """list_dm returns not-found message when no DM exists."""
        result = self.slack.list_dm("alice")
        self.assertIn("No DM conversation found", result)

    def test_list_dm_accepts_case_insensitive_username(self):
        """list_dm accepts username input with different casing."""
        self.slack.send_dm("alice", "Hey there")
        result = self.slack.list_dm("Alice")
        self.assertIn("Hey there", result)

    def test_list_dm_user_not_found(self):
        """list_dm returns user not found for unknown username."""
        result = self.slack.list_dm("nonexistent")
        self.assertEqual(result, "User 'nonexistent' not found")

    # --- create_channel (MCP: dict id, name, is_private or "already exists") ---
    def test_create_channel_success(self):
        """create_channel returns str with id, name, is_private."""
        result = self.slack.create_channel("new-channel", is_private=False)
        self.assertIn("'id'", result)
        self.assertIn("'name': 'new-channel'", result)
        self.assertIn("'is_private': False", result)
        self.assertIn("new-channel", self.slack.list_channels())

    def test_create_channel_already_exists(self):
        """create_channel returns already exists for duplicate name."""
        result = self.slack.create_channel("general")
        self.assertEqual(result, "Channel 'general' already exists")

    # --- rename_channel (MCP: "Channel X renamed to Y" or not found) ---
    def test_rename_channel_success(self):
        """rename_channel returns 'Channel X renamed to Y'."""
        result = self.slack.rename_channel("random", "random-chat")
        self.assertEqual(result, "Channel random renamed to random-chat")
        channel_names = self.slack.list_channels().split("\n")
        self.assertIn("random-chat", channel_names)
        self.assertNotIn("random", channel_names)

    def test_rename_channel_not_found(self):
        """rename_channel returns channel not found."""
        result = self.slack.rename_channel("nope", "newnope")
        self.assertEqual(result, "Channel 'nope' not found")

    # --- new conversation features ---
    def test_get_conversation_info_success(self):
        """get_conversation_info returns core channel metadata."""
        result = self.slack.get_conversation_info("general")
        parsed = ast.literal_eval(result)
        self.assertEqual(parsed["name"], "general")
        self.assertFalse(parsed["is_dm"])
        self.assertIn("members", parsed)
        self.assertIn("num_members", parsed)

    def test_get_conversation_info_not_found(self):
        """get_conversation_info returns channel not found."""
        result = self.slack.get_conversation_info("nope")
        self.assertEqual(result, "Channel 'nope' not found")

    def test_get_thread_replies_returns_root_and_replies_in_order(self):
        """get_thread_replies returns the root message and thread replies oldest to newest."""
        self.slack.reset()
        self.slack.initialize(
            preset_channels=[{"id": "C00000001", "name": "general", "members": ["U00000001", "U00000002"]}],
            preset_users=[
                {"id": "U00000001", "name": "user", "real_name": "User"},
                {"id": "U00000002", "name": "alice", "real_name": "Alice Smith"},
            ],
            preset_messages=[
                {"channel": "general", "text": "Root message", "user": "U00000001", "ts": "1000"},
                {"channel": "general", "text": "First reply", "user": "U00000002", "ts": "1001", "thread_ts": "1000"},
                {"channel": "general", "text": "Second reply", "user": "U00000001", "ts": "1002", "thread_ts": "1000"},
            ],
        )

        result = self.slack.get_thread_replies("general", "1000")
        parsed = ast.literal_eval(result)
        self.assertEqual([message["text"] for message in parsed], ["Root message", "First reply", "Second reply"])
        self.assertEqual(parsed[0]["from"], "user")
        self.assertEqual(parsed[1]["from"], "alice")

    def test_get_thread_replies_not_found(self):
        """get_thread_replies returns a helpful error when the thread root is missing."""
        result = self.slack.get_thread_replies("general", "9999")
        self.assertIn("Thread root", result)
        self.assertIn("not found", result)

    def test_update_message_success(self):
        """update_message changes the stored text and records edit metadata."""
        result = ast.literal_eval(self.slack.post_message("general", "Original text"))
        ts = result["ts"]

        update_result = self.slack.update_message("general", ts, "Updated text")
        parsed = ast.literal_eval(update_result)
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["text"], "Updated text")
        self.assertIn("edited", parsed)

        channel_id = self.slack._get_channel_id_by_name("general")
        stored = self.slack.database["messages"][f"{channel_id}:{ts}"]
        self.assertEqual(stored["text"], "Updated text")
        self.assertIn("edited", stored)

    def test_update_message_not_found(self):
        """update_message returns an error for an unknown message timestamp."""
        result = self.slack.update_message("general", "9999", "Updated text")
        self.assertIn("not found", result)

    def test_delete_message_success(self):
        """delete_message removes the message from storage and channel history."""
        result = ast.literal_eval(self.slack.post_message("general", "Delete me"))
        ts = result["ts"]
        channel_id = self.slack._get_channel_id_by_name("general")

        delete_result = ast.literal_eval(self.slack.delete_message("general", ts))
        self.assertTrue(delete_result["ok"])
        self.assertTrue(delete_result["deleted"])
        self.assertNotIn(f"{channel_id}:{ts}", self.slack.database["messages"])
        self.assertNotIn(ts, self.slack.database["channel_messages"][channel_id])

    def test_delete_message_not_found(self):
        """delete_message returns an error for an unknown message timestamp."""
        result = self.slack.delete_message("general", "9999")
        self.assertIn("not found", result)

    def test_lookup_user_by_email_success(self):
        """lookup_user_by_email returns the matching user record."""
        self.slack.invite_user("carol@example.com", "carol")
        result = self.slack.lookup_user_by_email("carol@example.com")
        self.assertIn("carol", result)
        self.assertIn("carol@example.com", result)

    def test_lookup_user_by_email_not_found(self):
        """lookup_user_by_email returns a clear not-found message."""
        result = self.slack.lookup_user_by_email("nobody@example.com")
        self.assertEqual(result, "User with email 'nobody@example.com' not found")

    def test_set_conversation_topic_success(self):
        """set_conversation_topic stores the topic on the channel."""
        result = ast.literal_eval(self.slack.set_conversation_topic("general", "Daily updates"))
        self.assertTrue(result["ok"])
        self.assertEqual(result["topic"], "Daily updates")
        channel_id = self.slack._get_channel_id_by_name("general")
        self.assertEqual(self.slack.database["channels"][channel_id]["topic"], "Daily updates")

    def test_set_conversation_purpose_success(self):
        """set_conversation_purpose stores the purpose on the channel."""
        result = ast.literal_eval(self.slack.set_conversation_purpose("general", "Team coordination"))
        self.assertTrue(result["ok"])
        self.assertEqual(result["purpose"], "Team coordination")
        channel_id = self.slack._get_channel_id_by_name("general")
        self.assertEqual(self.slack.database["channels"][channel_id]["purpose"], "Team coordination")

    def test_unarchive_conversation_success(self):
        """unarchive_conversation clears the archived flag."""
        self.slack.archive_channel("general")
        result = self.slack.unarchive_conversation("general")
        self.assertEqual(result, "Channel general unarchived")
        channel_id = self.slack._get_channel_id_by_name("general")
        self.assertFalse(self.slack.database["channels"][channel_id]["is_archived"])

    def test_remove_reaction_success(self):
        """remove_reaction removes the current user's matching reaction."""
        result = ast.literal_eval(self.slack.post_message("general", "React then remove"))
        ts = result["ts"]
        self.slack.add_reaction("general", ts, "thumbsup")

        remove_result = self.slack.remove_reaction("general", ts, "thumbsup")
        self.assertEqual(remove_result, f"Removed :thumbsup: from message {ts}")

        channel_id = self.slack._get_channel_id_by_name("general")
        self.assertNotIn(f"{channel_id}:{ts}", self.slack.database["reactions"])

    def test_list_pins_success(self):
        """list_pins returns pinned timestamps for the channel."""
        result = ast.literal_eval(self.slack.post_message("general", "Pin me"))
        ts = result["ts"]
        self.slack.pin_message("general", ts)

        pins = ast.literal_eval(self.slack.list_pins("general"))
        self.assertIn(ts, pins)

    def test_remove_pin_success(self):
        """remove_pin removes a pinned timestamp from the channel."""
        result = ast.literal_eval(self.slack.post_message("general", "Pin then remove"))
        ts = result["ts"]
        self.slack.pin_message("general", ts)

        remove_result = self.slack.remove_pin("general", ts)
        self.assertEqual(remove_result, f"Message {ts} unpinned in general")
        pins = ast.literal_eval(self.slack.list_pins("general"))
        self.assertNotIn(ts, pins)

    def test_join_conversation_success(self):
        """join_conversation adds the current user to a channel they are not yet in."""
        self.slack.create_channel("fresh-channel")
        self.slack.leave_conversation("fresh-channel")

        join_result = self.slack.join_conversation("fresh-channel")
        self.assertEqual(join_result, f"User {self.test_user_id} joined fresh-channel")
        members = ast.literal_eval(self.slack.get_channel_members("fresh-channel"))
        self.assertIn(self.test_user_id, members)

    def test_leave_conversation_success(self):
        """leave_conversation removes the current user from the channel member list."""
        self.slack.create_channel("exit-channel")
        leave_result = self.slack.leave_conversation("exit-channel")
        self.assertEqual(leave_result, f"User {self.test_user_id} left exit-channel")
        members = ast.literal_eval(self.slack.get_channel_members("exit-channel"))
        self.assertNotIn(self.test_user_id, members)

    # --- Preset content and reset ---
    def test_initialization_with_preset(self):
        """Preset channels and users are loaded."""
        self.assertIn("channels", self.slack.database)
        self.assertIn("users", self.slack.database)
        self.assertIn("messages", self.slack.database)
        self.assertGreater(len(self.slack.database["channels"]), 0)
        self.assertGreater(len(self.slack.database["users"]), 0)

    def test_preset_messages_in_history(self):
        """Preset messages appear in get_channel_history."""
        result = self.slack.get_channel_history("general", limit=20)
        parsed = ast.literal_eval(result)
        self.assertGreater(len(parsed), 0)
        self.assertTrue(
            any("Hello everyone" in t or "standup" in t for t in parsed),
            "Preset message text should appear in history",
        )

    def test_reset(self):
        """reset clears state and re-initializes."""
        self.slack.send_message("general", "extra")
        self.slack.reset()
        result = self.slack.list_channels()
        self.assertEqual(result, "No channels found.")
        self.assertEqual(len(self.slack.database["channels"]), 0)


if __name__ == "__main__":
    unittest.main()
