from ..basic_env import BasicEnvironment, log_tool_call, utc_iso_now, load_preset_file
from typing import Dict, Any, Optional, List, Union
from pathlib import Path
import json


class GCalendar(BasicEnvironment):
    """
    Mock Google Calendar environment for testing agent interactions.

    Simulates Google Calendar API functionality using an in-memory database.
    All methods match the names from the gcalendar MCP server for compatibility.
    """

    def __init__(self, app_name: str = "gcalendar"):
        super().__init__(app_name)
        self._calendar_counter = 0
        self._event_counter = 0
        self.current_day: Optional[str] = None

    def initialize(self, preset_data: Optional[Union[List[Dict[str, Any]], Dict[str, Any]]] = None) -> None:
        super().initialize()

        if "calendars" not in self.database:
            self.database["calendars"] = {}
        if "events" not in self.database:
            self.database["events"] = {}

        # Ensure primary calendar exists if empty
        if not self.database["calendars"]:
            self._create_calendar_entry("Primary", description="", primary=True, calendar_id="primary")
        if "primary" not in self.database["events"]:
            self.database["events"]["primary"] = {}

        if preset_data is not None:
            self.load_preset_events(preset_data)

    def reset(self) -> None:
        super().reset()
        self._calendar_counter = 0
        self._event_counter = 0
        self.initialize()

    def _resolve_calendar_id(self, calendar_id: str) -> Optional[str]:
        """Resolve 'primary' to actual primary calendar id."""
        if calendar_id == "primary":
            for cid, cal in self.database["calendars"].items():
                if cal.get("primary"):
                    return cid
            return "primary" if "primary" in self.database["calendars"] else None
        return calendar_id if calendar_id in self.database["calendars"] else None

    def _generate_calendar_id(self) -> str:
        self._calendar_counter += 1
        return f"cal_{self._calendar_counter:06d}"

    def _generate_event_id(self) -> str:
        self._event_counter += 1
        return f"evt_{self._event_counter:06d}"

    def _create_calendar_entry(
        self,
        name: str,
        description: str = "",
        primary: bool = False,
        calendar_id: Optional[str] = None,
    ) -> str:
        cid = calendar_id or self._generate_calendar_id()
        self.database["calendars"][cid] = {
            "id": cid,
            "summary": name,
            "description": description,
            "primary": primary,
            "accessRole": "owner",
            "timeZone": "UTC",
            "location": "",
        }
        self.database["events"][cid] = {}
        return cid

    def _event_start_value(self, event: Dict[str, Any]) -> str:
        """Return start as comparable string (dateTime or date)."""
        start = event.get("start", {})
        return start.get("dateTime") or start.get("date") or ""

    def _event_end_value(self, event: Dict[str, Any]) -> str:
        end = event.get("end", {})
        return end.get("dateTime") or end.get("date") or ""

    def _events_in_range(
        self,
        calendar_id: str,
        time_min: Optional[str] = None,
        time_max: Optional[str] = None,
        max_results: int = 10,
    ) -> List[Dict[str, Any]]:
        events = self.database["events"].get(calendar_id, {})
        out = []
        for ev in events.values():
            start_val = self._event_start_value(ev)
            if time_min and start_val < time_min:
                continue
            if time_max and start_val > time_max:
                continue
            out.append(ev)
        out.sort(key=self._event_start_value)
        return out[:max_results]

    # --- Calendar management ---

    @log_tool_call
    def list_calendars(self) -> Any:
        """List all calendars for the authenticated user."""
        self.initialize()
        result = []
        for cal in self.database["calendars"].values():
            result.append({
                "id": cal["id"],
                "summary": cal["summary"],
                "primary": cal.get("primary", False),
                "access_role": cal.get("accessRole", "unknown"),
            })
        if not result:
            return "No calendars found."
        return result

    @log_tool_call
    def create_calendar(self, name: str, description: str = "") -> str:
        """Create a new calendar."""
        self.initialize()
        cid = self._create_calendar_entry(name, description=description, primary=False)
        return f"Calendar created: {name} (ID: {cid})"

    @log_tool_call
    def delete_calendar(self, calendar_id: str) -> str:
        """Delete a calendar (cannot delete primary calendar)."""
        self.initialize()
        cid = self._resolve_calendar_id(calendar_id)
        if cid is None:
            return f"Error deleting calendar: Calendar {calendar_id} not found."
        cal = self.database["calendars"].get(cid)
        if cal and cal.get("primary"):
            return "Error deleting calendar: Cannot delete primary calendar."
        if cid not in self.database["calendars"]:
            return f"Error deleting calendar: Calendar {cid} not found."
        del self.database["calendars"][cid]
        del self.database["events"][cid]
        return f"Calendar {cid} deleted successfully."

    # --- Event management ---

    @log_tool_call
    def list_events(self, calendar_id: str = "primary", max_results: int = 10) -> Any:
        """List upcoming events from a calendar."""
        self.initialize()
        cid = self._resolve_calendar_id(calendar_id)
        if cid is None:
            return "Calendar not found."
        now = utc_iso_now()
        events = self._events_in_range(cid, time_min=now, max_results=max_results)
        if not events:
            return "No upcoming events found."
        result = []
        for ev in events:
            start = self._event_start_value(ev)
            result.append({
                "id": ev["id"],
                "summary": ev.get("summary", "No title"),
                "start": start,
                "description": ev.get("description", ""),
                "location": ev.get("location", ""),
            })
        return result

    @log_tool_call
    def create_event(
        self,
        calendar_id: str,
        title: str,
        start_time: str,
        end_time: str,
        description: str = "",
        location: str = "",
        timezone: str = "UTC",
    ) -> str:
        """Create a new event in a calendar."""
        self.initialize()
        cid = self._resolve_calendar_id(calendar_id)
        if cid is None:
            return f"Error creating event: Calendar {calendar_id} not found."
        eid = self._generate_event_id()
        now = utc_iso_now()
        self.database["events"][cid][eid] = {
            "id": eid,
            "summary": title,
            "description": description,
            "location": location,
            "start": {"dateTime": start_time, "timeZone": timezone},
            "end": {"dateTime": end_time, "timeZone": timezone},
            "status": "confirmed",
            "created": now,
            "updated": now,
            "creator": {"email": "user@example.com"},
            "organizer": {"email": "user@example.com"},
        }
        return f"Event created: {title} (ID: {eid})"

    @log_tool_call
    def update_event(
        self,
        calendar_id: str,
        event_id: str,
        title: Optional[str] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        description: Optional[str] = None,
        location: Optional[str] = None,
        timezone: str = "UTC",
    ) -> str:
        """Update an existing event."""
        self.initialize()
        cid = self._resolve_calendar_id(calendar_id)
        if cid is None:
            return f"Error updating event: Calendar {calendar_id} not found."
        events = self.database["events"].get(cid, {})
        if event_id not in events:
            return f"Error updating event: Event {event_id} not found."
        ev = events[event_id]
        if title is not None:
            ev["summary"] = title
        if description is not None:
            ev["description"] = description
        if location is not None:
            ev["location"] = location
        if start_time is not None:
            ev["start"] = {"dateTime": start_time, "timeZone": timezone}
        if end_time is not None:
            ev["end"] = {"dateTime": end_time, "timeZone": timezone}
        ev["updated"] = utc_iso_now()
        return f"Event updated: {ev['summary']} (ID: {ev['id']})"

    @log_tool_call
    def delete_event(self, calendar_id: str, event_id: str) -> str:
        """Delete an event from a calendar."""
        self.initialize()
        cid = self._resolve_calendar_id(calendar_id)
        if cid is None:
            return f"Error deleting event: Calendar {calendar_id} not found."
        events = self.database["events"].get(cid, {})
        if event_id not in events:
            return f"Error deleting event: Event {event_id} not found."
        del events[event_id]
        return f"Event {event_id} deleted successfully."

    @log_tool_call
    def get_event(self, calendar_id: str, event_id: str) -> Any:
        """Get detailed information about a specific event."""
        self.initialize()
        cid = self._resolve_calendar_id(calendar_id)
        if cid is None:
            return f"Error getting event: Calendar {calendar_id} not found."
        events = self.database["events"].get(cid, {})
        if event_id not in events:
            return f"Error getting event: Event {event_id} not found."
        ev = events[event_id]
        start = self._event_start_value(ev)
        end = self._event_end_value(ev)
        return {
            "id": ev["id"],
            "summary": ev.get("summary", "No title"),
            "description": ev.get("description", ""),
            "location": ev.get("location", ""),
            "start": start,
            "end": end,
            "status": ev.get("status", ""),
            "created": ev.get("created", ""),
            "updated": ev.get("updated", ""),
            "creator": ev.get("creator", {}).get("email", ""),
            "organizer": ev.get("organizer", {}).get("email", ""),
        }

    @log_tool_call
    def search_events(self, query: str, calendar_id: str = "primary", max_results: int = 10) -> Any:
        """Search for events by text query."""
        self.initialize()
        cid = self._resolve_calendar_id(calendar_id)
        if cid is None:
            return f"Error searching events: Calendar {calendar_id} not found."
        events = list(self.database["events"].get(cid, {}).values())
        q = query.strip().lower()
        if not q:
            return f"No events found matching query: {query}"
        matched = [ev for ev in events if q in (ev.get("summary") or "").lower() or q in (ev.get("description") or "").lower()]
        matched.sort(key=self._event_start_value)
        matched = matched[:max_results]
        if not matched:
            return f"No events found matching query: {query}"
        result = []
        for ev in matched:
            result.append({
                "id": ev["id"],
                "summary": ev.get("summary", "No title"),
                "start": self._event_start_value(ev),
                "description": ev.get("description", ""),
                "location": ev.get("location", ""),
            })
        return result

    @log_tool_call
    def get_calendar_info(self, calendar_id: str) -> Any:
        """Get detailed information about a calendar."""
        self.initialize()
        cid = self._resolve_calendar_id(calendar_id)
        if cid is None:
            return f"Error getting calendar info: Calendar {calendar_id} not found."
        cal = self.database["calendars"][cid]
        return {
            "id": cal["id"],
            "summary": cal.get("summary", ""),
            "description": cal.get("description", ""),
            "location": cal.get("location", ""),
            "timeZone": cal.get("timeZone", ""),
            "conferenceProperties": cal.get("conferenceProperties", {}),
        }


    @log_tool_call
    def list_events_by_date_range(
        self,
        calendar_id: str,
        start_date: str,
        end_date: str,
        max_results: int = 50,
    ) -> Any:
        """List events within a specific date range."""
        self.initialize()
        cid = self._resolve_calendar_id(calendar_id)
        if cid is None:
            return f"Error: Calendar {calendar_id} not found."
        time_min = start_date
        time_max = end_date
        if "T" not in time_max:
            time_max = time_max + "T23:59:59.999999Z"
        events = self._events_in_range(cid, time_min=time_min, time_max=time_max, max_results=max_results)
        if not events:
            return f"No events found between {start_date} and {end_date}."
        result = []
        for ev in events:
            result.append({
                "id": ev["id"],
                "summary": ev.get("summary", "No title"),
                "start": self._event_start_value(ev),
                "end": self._event_end_value(ev),
                "description": ev.get("description", ""),
                "location": ev.get("location", ""),
                "status": ev.get("status", ""),
            })
        return result

    @log_tool_call
    def create_all_day_event(
        self,
        calendar_id: str,
        title: str,
        date: str,
        description: str = "",
        location: str = "",
    ) -> str:
        """Create an all-day event."""
        self.initialize()
        cid = self._resolve_calendar_id(calendar_id)
        if cid is None:
            return f"Error creating all-day event: Calendar {calendar_id} not found."
        eid = self._generate_event_id()
        now = utc_iso_now()
        self.database["events"][cid][eid] = {
            "id": eid,
            "summary": title,
            "description": description,
            "location": location,
            "start": {"date": date},
            "end": {"date": date},
            "status": "confirmed",
            "created": now,
            "updated": now,
            "creator": {"email": "user@example.com"},
            "organizer": {"email": "user@example.com"},
        }
        return f"All-day event created: {title} (ID: {eid})"

    # --- Preset loading ---

    def load_preset_events(self, preset_data: Union[List[Dict[str, Any]], Dict[str, Any]]) -> None:
        """
        Load preset calendars and events.

        preset_data can be a dict with "app_name" and "data", or a list of items.
        data can be:
        - A list of event dicts: each has "calendar_id" (optional, default "primary"),
          "title", and either ("start_time", "end_time") for timed events or "date" for all-day.
          Optional: "description", "location".
        - A dict with "calendars": [ { "name", "description", "primary" } ] and
          "events": [ ... ].
        """
        self.initialize()

        if isinstance(preset_data, dict):
            if "app_name" in preset_data:
                self.app_name = preset_data["app_name"]
            if "current_day" in preset_data:
                self.current_day = str(preset_data["current_day"])
            data = preset_data.get("data", preset_data)
        else:
            data = preset_data

        if isinstance(data, dict):
            calendars = data.get("calendars", [])
            events = data.get("events", [])
        elif isinstance(data, list):
            calendars = []
            events = data
        else:
            calendars = []
            events = []

        for cal_entry in calendars:
            name = cal_entry.get("name") or cal_entry.get("summary")
            if not name:
                continue
            desc = cal_entry.get("description", "")
            primary = cal_entry.get("primary", False)
            cid = "primary" if primary else None
            self._create_calendar_entry(name, description=desc, primary=primary, calendar_id=cid)

        # Resolve calendar name -> id for event preset (e.g. "Work" -> cal_000002)
        name_to_id = {c["summary"]: c["id"] for c in self.database["calendars"].values()}
        name_to_id["primary"] = name_to_id.get("Primary") or "primary"

        for ev in events:
            cal_id = ev.get("calendar_id", "primary")
            cal_id = name_to_id.get(cal_id, cal_id)
            title = ev.get("title") or ev.get("summary", "Untitled")
            desc = ev.get("description", "")
            loc = ev.get("location", "")
            if ev.get("date"):
                self.create_all_day_event(cal_id, title, ev["date"], description=desc, location=loc)
            else:
                start_time = ev.get("start_time") or ev.get("start")
                end_time = ev.get("end_time") or ev.get("end")
                if start_time and end_time:
                    self.create_event(cal_id, title, start_time, end_time, description=desc, location=loc)

    def load_default_preset(self, preset_file: Optional[str] = None) -> None:
        """Load default preset from YAML or JSON file (default_gcalendar_preset.yaml in same dir)."""
        if preset_file is None:
            preset_file = Path(__file__).parent / "default_gcalendar_preset.yaml"
        path = Path(preset_file)
        try:
            preset = load_preset_file(path)
            self.load_preset_events(preset)
        except FileNotFoundError:
            raise
        except (json.JSONDecodeError, ValueError, IOError) as e:
            raise ValueError(f"Failed to load preset from {preset_file}: {e}") from e

    # ===== New scheduling features =====

    @log_tool_call
    def patch_event(
        self,
        calendar_id: str,
        event_id: str,
        title: Optional[str] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        description: Optional[str] = None,
        location: Optional[str] = None,
        timezone: str = "UTC",
    ) -> str:
        """Partially update an existing event."""
        return self.update_event(
            calendar_id=calendar_id,
            event_id=event_id,
            title=title,
            start_time=start_time,
            end_time=end_time,
            description=description,
            location=location,
            timezone=timezone,
        )

    @log_tool_call
    def query_freebusy(
        self,
        calendar_ids: Optional[List[str]] = None,
        time_min: Optional[str] = None,
        time_max: Optional[str] = None,
    ) -> Any:
        """Return busy time ranges for calendars within the requested window."""
        self.initialize()
        calendar_ids = calendar_ids or ["primary"]

        result = {"calendars": {}}
        for calendar_id in calendar_ids:
            cid = self._resolve_calendar_id(calendar_id)
            if cid is None:
                result["calendars"][calendar_id] = {"errors": [f"Calendar {calendar_id} not found."]}
                continue

            busy = []
            for ev in self.database["events"].get(cid, {}).values():
                start_val = self._event_start_value(ev)
                end_val = self._event_end_value(ev)
                if time_min and end_val and end_val < time_min:
                    continue
                if time_max and start_val and start_val > time_max:
                    continue
                busy.append({"start": start_val, "end": end_val})

            busy.sort(key=lambda item: item["start"])
            result["calendars"][cid] = {"busy": busy}

        return result

    @log_tool_call
    def move_event(self, source_calendar_id: str, event_id: str, destination_calendar_id: str) -> str:
        """Move an event from one calendar to another."""
        self.initialize()
        source_cid = self._resolve_calendar_id(source_calendar_id)
        if source_cid is None:
            return f"Error moving event: Calendar {source_calendar_id} not found."
        dest_cid = self._resolve_calendar_id(destination_calendar_id)
        if dest_cid is None:
            return f"Error moving event: Calendar {destination_calendar_id} not found."

        source_events = self.database["events"].get(source_cid, {})
        if event_id not in source_events:
            return f"Error moving event: Event {event_id} not found."

        event = source_events.pop(event_id)
        event["updated"] = utc_iso_now()
        self.database["events"][dest_cid][event_id] = event
        return f"Event {event_id} moved from {source_cid} to {dest_cid}"

    @log_tool_call
    def patch_calendar(
        self,
        calendar_id: str,
        summary: Optional[str] = None,
        description: Optional[str] = None,
        location: Optional[str] = None,
        time_zone: Optional[str] = None,
    ) -> str:
        """Partially update a calendar."""
        self.initialize()
        cid = self._resolve_calendar_id(calendar_id)
        if cid is None:
            return f"Error updating calendar: Calendar {calendar_id} not found."
        cal = self.database["calendars"][cid]
        if summary is not None:
            cal["summary"] = summary
        if description is not None:
            cal["description"] = description
        if location is not None:
            cal["location"] = location
        if time_zone is not None:
            cal["timeZone"] = time_zone
        return f"Calendar updated: {cal['summary']} (ID: {cid})"

    @log_tool_call
    def update_calendar(
        self,
        calendar_id: str,
        summary: Optional[str] = None,
        description: Optional[str] = None,
        location: Optional[str] = None,
        time_zone: Optional[str] = None,
    ) -> str:
        """Update a calendar."""
        return self.patch_calendar(
            calendar_id=calendar_id,
            summary=summary,
            description=description,
            location=location,
            time_zone=time_zone,
        )

    @log_tool_call
    def quick_add_event(self, calendar_id: str, text: str) -> str:
        """Create a simple quick-add style event from free-form text."""
        self.initialize()
        cid = self._resolve_calendar_id(calendar_id)
        if cid is None:
            return f"Error creating event: Calendar {calendar_id} not found."

        title = text.strip() or "Untitled quick add event"
        eid = self._generate_event_id()
        now = utc_iso_now()
        self.database["events"][cid][eid] = {
            "id": eid,
            "summary": title,
            "description": "",
            "location": "",
            "start": {"dateTime": now, "timeZone": "UTC"},
            "end": {"dateTime": now, "timeZone": "UTC"},
            "status": "confirmed",
            "created": now,
            "updated": now,
            "creator": {"email": "user@example.com"},
            "organizer": {"email": "user@example.com"},
        }
        return f"Quick-add event created: {title} (ID: {eid})"


# Maps each decorated mock tool to the closest real Google Calendar API method name(s).
# Search/date-range helpers map to calendar.events.list; local current-date lookup has no direct API equivalent.
# Estimated surface coverage: 18 decorated mock tools / 37 mapped Google Calendar API methods ~= 48.6%.
GOOGLE_CALENDAR_TOOL_TO_API_METHODS = {
    "list_calendars": "calendar.calendarList.list",
    "create_calendar": "calendar.calendars.insert",
    "delete_calendar": "calendar.calendars.delete",
    "list_events": "calendar.events.list",
    "create_event": "calendar.events.insert",
    "update_event": "calendar.events.update",
    "delete_event": "calendar.events.delete",
    "get_event": "calendar.events.get",
    "search_events": "calendar.events.list",
    "get_calendar_info": "calendar.calendars.get",
    "list_events_by_date_range": "calendar.events.list",
    "create_all_day_event": "calendar.events.insert",
    "patch_event": "calendar.events.patch",
    "query_freebusy": "calendar.freebusy.query",
    "move_event": "calendar.events.move",
    "patch_calendar": "calendar.calendars.patch",
    "update_calendar": "calendar.calendars.update",
    "quick_add_event": "calendar.events.quickAdd",
}
