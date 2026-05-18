import unittest
import os
from pathlib import Path

if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    if str(project_root) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(project_root))

from src.environment.gcalendar.gcalendar import GCalendar


class TestGCalendar(unittest.TestCase):
    """Test suite for GCalendar mock environment with default preset."""

    def setUp(self):
        self.test_db_path = "test_gcalendar_db.json"
        self.gcal = GCalendar(app_name="test_gcalendar")
        self.gcal.initialize()
        self.gcal.load_default_preset()

    def tearDown(self):
        if os.path.exists(self.test_db_path):
            os.remove(self.test_db_path)
        default_path = f"{self.gcal.app_name}_data.json"
        if os.path.exists(default_path):
            os.remove(default_path)

    def _work_calendar_id(self):
        for c in self.gcal.list_calendars():
            if isinstance(c, dict) and c.get("summary") == "Work":
                return c["id"]
        return None

    def test_initialization_with_preset(self):
        self.assertTrue(self.gcal._initialized)
        self.assertIn("calendars", self.gcal.database)
        self.assertIn("events", self.gcal.database)
        cals = self.gcal.list_calendars()
        self.assertIsInstance(cals, list)
        self.assertGreaterEqual(len(cals), 2)
        summaries = [c["summary"] for c in cals if isinstance(c, dict)]
        self.assertIn("Primary", summaries)
        self.assertIn("Work", summaries)

    def test_list_calendars(self):
        result = self.gcal.list_calendars()
        self.assertIsInstance(result, list)
        self.assertNotEqual(result, "No calendars found.")
        primary = next((c for c in result if isinstance(c, dict) and c.get("primary")), None)
        self.assertIsNotNone(primary)
        self.assertEqual(primary["id"], "primary")

    def test_list_events_primary(self):
        result = self.gcal.list_events("primary", max_results=10)
        self.assertIsInstance(result, list)
        self.assertNotEqual(result, "No upcoming events found.")
        self.assertGreater(len(result), 0)
        self.assertIn("summary", result[0])
        self.assertIn("start", result[0])
        self.assertIn("id", result[0])

    def test_list_events_work(self):
        work_id = self._work_calendar_id()
        self.assertIsNotNone(work_id)
        result = self.gcal.list_events(work_id, max_results=10)
        self.assertIsInstance(result, list)
        self.assertNotEqual(result, "No upcoming events found.")
        summaries = [e["summary"] for e in result if isinstance(e, dict)]
        self.assertIn("Sprint planning", summaries)

    def test_list_events_nonexistent_calendar(self):
        result = self.gcal.list_events("nonexistent_cal_id")
        self.assertIn("not found", result)

    def test_get_event(self):
        events = self.gcal.list_events("primary", max_results=1)
        self.assertIsInstance(events, list)
        self.assertGreater(len(events), 0)
        evt_id = events[0]["id"]
        result = self.gcal.get_event("primary", evt_id)
        self.assertIsInstance(result, dict)
        self.assertIn("summary", result)
        self.assertIn("start", result)
        self.assertIn("end", result)
        self.assertIn("description", result)

    def test_get_event_nonexistent(self):
        result = self.gcal.get_event("primary", "nonexistent_evt")
        self.assertIn("not found", result)

    def test_get_calendar_info(self):
        result = self.gcal.get_calendar_info("primary")
        self.assertIsInstance(result, dict)
        self.assertEqual(result.get("id"), "primary")
        self.assertIn("summary", result)
        self.assertIn("timeZone", result)

    def test_get_calendar_info_nonexistent(self):
        result = self.gcal.get_calendar_info("nonexistent")
        self.assertIn("not found", result)

    def test_create_event(self):
        result = self.gcal.create_event(
            "primary",
            "New meeting",
            "2026-04-01T10:00:00Z",
            "2026-04-01T11:00:00Z",
            description="Test",
            location="Room 1",
        )
        self.assertIn("Event created:", result)
        self.assertIn("(ID:", result)
        events = self.gcal.list_events("primary", max_results=20)
        summaries = [e["summary"] for e in events if isinstance(e, dict)]
        self.assertIn("New meeting", summaries)

    def test_create_all_day_event(self):
        result = self.gcal.create_all_day_event("primary", "Day off", "2026-04-10", description="Vacation")
        self.assertIn("All-day event created:", result)
        events = self.gcal.list_events_by_date_range("primary", "2026-04-09T00:00:00Z", "2026-04-11T00:00:00Z")
        self.assertIsInstance(events, list)
        summaries = [e["summary"] for e in events if isinstance(e, dict)]
        self.assertIn("Day off", summaries)

    def test_update_event(self):
        events = self.gcal.list_events("primary", max_results=1)
        evt_id = events[0]["id"]
        result = self.gcal.update_event("primary", evt_id, title="Updated title", description="Updated desc")
        self.assertIn("Event updated:", result)
        ev = self.gcal.get_event("primary", evt_id)
        self.assertEqual(ev["summary"], "Updated title")
        self.assertEqual(ev["description"], "Updated desc")

    def test_delete_event(self):
        events = self.gcal.list_events("primary", max_results=1)
        evt_id = events[0]["id"]
        result = self.gcal.delete_event("primary", evt_id)
        self.assertIn("deleted successfully", result)
        ev = self.gcal.get_event("primary", evt_id)
        self.assertIn("not found", ev)

    def test_search_events(self):
        result = self.gcal.search_events("standup", calendar_id="primary")
        self.assertIsInstance(result, list)
        self.assertGreater(len(result), 0)
        self.assertIn("standup", result[0]["summary"].lower())
        result_empty = self.gcal.search_events("xyznonexistent123", calendar_id="primary")
        self.assertIn("No events found", result_empty)

    def test_list_events_by_date_range(self):
        result = self.gcal.list_events_by_date_range(
            "primary", "2026-03-01T00:00:00Z", "2026-03-06T23:59:59Z", max_results=10
        )
        self.assertIsInstance(result, list)
        self.assertGreater(len(result), 0)
        for ev in result:
            self.assertIn("start", ev)
            self.assertIn("end", ev)

    def test_list_events_by_date_range_empty(self):
        result = self.gcal.list_events_by_date_range(
            "primary", "2020-01-01T00:00:00Z", "2020-01-02T00:00:00Z"
        )
        self.assertIn("No events found between", result)

    def test_patch_event(self):
        create_result = self.gcal.create_event(
            "primary",
            "Patch me",
            "2026-05-01T10:00:00Z",
            "2026-05-01T11:00:00Z",
        )
        evt_id = create_result.split("(ID: ")[1].rstrip(")")
        result = self.gcal.patch_event("primary", evt_id, title="Patched title")
        self.assertIn("Event updated:", result)
        ev = self.gcal.get_event("primary", evt_id)
        self.assertEqual(ev["summary"], "Patched title")

    def test_query_freebusy(self):
        result = self.gcal.query_freebusy(
            calendar_ids=["primary"],
            time_min="2026-03-01T00:00:00Z",
            time_max="2026-03-31T23:59:59Z",
        )
        self.assertIsInstance(result, dict)
        self.assertIn("calendars", result)
        self.assertIn("primary", result["calendars"])
        self.assertIn("busy", result["calendars"]["primary"])

    def test_move_event(self):
        self.gcal.create_calendar("MoveTarget", description="")
        cals = self.gcal.list_calendars()
        target_id = next(c["id"] for c in cals if isinstance(c, dict) and c["summary"] == "MoveTarget")
        create_result = self.gcal.create_event(
            "primary",
            "Move me",
            "2026-05-02T09:00:00Z",
            "2026-05-02T10:00:00Z",
        )
        evt_id = create_result.split("(ID: ")[1].rstrip(")")

        result = self.gcal.move_event("primary", evt_id, target_id)
        self.assertIn("moved", result)
        self.assertIn(evt_id, self.gcal.database["events"][target_id])
        self.assertNotIn(evt_id, self.gcal.database["events"]["primary"])

    def test_patch_calendar(self):
        result = self.gcal.patch_calendar("primary", summary="Patched Primary", description="New description")
        self.assertIn("Calendar updated:", result)
        cal = self.gcal.get_calendar_info("primary")
        self.assertEqual(cal["summary"], "Patched Primary")
        self.assertEqual(cal["description"], "New description")

    def test_update_calendar(self):
        self.gcal.create_calendar("UpdateTarget", description="")
        cals = self.gcal.list_calendars()
        target_id = next(c["id"] for c in cals if isinstance(c, dict) and c["summary"] == "UpdateTarget")
        result = self.gcal.update_calendar(target_id, summary="Updated Calendar", location="Remote")
        self.assertIn("Calendar updated:", result)
        cal = self.gcal.get_calendar_info(target_id)
        self.assertEqual(cal["summary"], "Updated Calendar")
        self.assertEqual(cal["location"], "Remote")

    def test_quick_add_event(self):
        result = self.gcal.quick_add_event("primary", "Quick planning sync")
        self.assertIn("Quick-add event created:", result)
        self.assertIn("Quick planning sync", result)
        evt_id = result.split("(ID: ")[1].rstrip(")")
        ev = self.gcal.get_event("primary", evt_id)
        self.assertEqual(ev["summary"], "Quick planning sync")

    def test_create_calendar(self):
        result = self.gcal.create_calendar("TestCal", description="Test calendar")
        self.assertIn("Calendar created:", result)
        self.assertIn("(ID:", result)
        cals = self.gcal.list_calendars()
        summaries = [c["summary"] for c in cals if isinstance(c, dict)]
        self.assertIn("TestCal", summaries)

    def test_delete_calendar_non_primary(self):
        self.gcal.create_calendar("ToDelete", description="")
        cals = self.gcal.list_calendars()
        to_del = next(c["id"] for c in cals if isinstance(c, dict) and c["summary"] == "ToDelete")
        result = self.gcal.delete_calendar(to_del)
        self.assertIn("deleted successfully", result)
        summaries = [c["summary"] for c in self.gcal.list_calendars() if isinstance(c, dict)]
        self.assertNotIn("ToDelete", summaries)

    def test_cannot_delete_primary_calendar(self):
        result = self.gcal.delete_calendar("primary")
        self.assertIn("Cannot delete primary", result)
        self.assertIn("primary", self.gcal.database["calendars"])

    def test_load_preset_events_inline(self):
        g = GCalendar(app_name="test_inline")
        g.initialize()
        g.load_preset_events({
            "data": {
                "events": [
                    {
                        "calendar_id": "primary",
                        "title": "Inline event",
                        "start_time": "2026-06-01T12:00:00Z",
                        "end_time": "2026-06-01T13:00:00Z",
                    }
                ]
            }
        })
        events = g.list_events("primary", max_results=5)
        self.assertIsInstance(events, list)
        self.assertGreater(len(events), 0)
        self.assertEqual(events[0]["summary"], "Inline event")

    def test_initialize_with_preset_data(self):
        g = GCalendar(app_name="test_init_preset")
        g.initialize(preset_data={
            "data": {
                "events": [
                    {"title": "One", "start_time": "2026-05-01T09:00:00Z", "end_time": "2026-05-01T10:00:00Z"}
                ]
            }
        })
        events = g.list_events("primary", max_results=5)
        self.assertIsInstance(events, list)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["summary"], "One")

    def test_load_default_preset_file_not_found(self):
        g = GCalendar(app_name="test_missing")
        g.initialize()
        with self.assertRaises(FileNotFoundError):
            g.load_default_preset(preset_file="/nonexistent/preset.yaml")

    def test_save_and_load_data(self):
        self.gcal.create_calendar("SavedCal", description="")
        self.gcal.save_data(self.test_db_path)
        self.assertTrue(os.path.exists(self.test_db_path))

        g2 = GCalendar(app_name="test_gcalendar")
        g2.load_data(self.test_db_path)
        g2.initialize()
        cals = g2.list_calendars()
        summaries = [c["summary"] for c in cals if isinstance(c, dict)]
        self.assertIn("SavedCal", summaries)
        self.assertIn("Primary", summaries)

    def test_reset(self):
        self.assertGreater(len(self.gcal.database["calendars"]), 0)
        self.gcal.reset()
        # After reset, initialize() recreates default primary calendar only (no preset)
        self.assertEqual(len(self.gcal.database["calendars"]), 1)
        self.assertIn("primary", self.gcal.database["calendars"])
        result = self.gcal.list_events("primary", max_results=5)
        self.assertEqual(result, "No upcoming events found.")

    def test_tool_call_log(self):
        self.gcal.list_calendars()
        self.gcal.list_events("primary")
        self.assertGreater(len(self.gcal.tool_call_log), 0)
        names = [e["name"] for e in self.gcal.tool_call_log]
        self.assertIn("list_calendars", names)
        self.assertIn("list_events", names)


if __name__ == "__main__":
    unittest.main()
