from ..basic_env import BasicEnvironment, log_tool_call, load_preset_file
from typing import Dict, Any, Optional
import copy
import json
from pathlib import Path


class Website(BasicEnvironment):
	"""Mock website environment for reading and updating webpage content."""

	def __init__(self, app_name: str = "website"):
		"""
		Initialize the website mock environment.

		Args:
			app_name: Name identifier for this app instance
		"""
		super().__init__(app_name)

	def initialize(
		self,
		preset: Optional[Dict[str, Any]] = None,
		preset_websites: Optional[Dict[str, str]] = None,
	) -> None:
		"""
		Initialize the website environment.

		Args:
			preset: Optional full preset dict with optional "app_name" and "data".
				Website content can be under "data.websites" or "data.web_content".
			preset_websites: Optional mapping url -> page content (used when preset is None).
		"""
		if preset is not None and isinstance(preset, dict):
			self._preset_snapshot = copy.deepcopy(preset)
			if "app_name" in preset:
				self.app_name = preset["app_name"]
			data = preset.get("data", preset)
			if isinstance(data, dict):
				websites = data.get("websites")
				if not isinstance(websites, dict):
					websites = data.get("web_content")
				if isinstance(websites, dict):
					preset_websites = websites

		super().initialize()

		if "websites" not in self.database:
			self.database["websites"] = {}

		if preset_websites:
			self.load_preset_websites(preset_websites)

	def load_preset_websites(self, preset_websites: Dict[str, str]) -> None:
		"""
		Load website content into the database.

		Args:
			preset_websites: Mapping of URL keys to webpage text content.
		"""
		self.initialize()
		for url, content in preset_websites.items():
			normalized = self._normalize_url(url)
			self.database["websites"][normalized] = str(content)

	def load_default_preset(self, preset_file: Optional[str] = None) -> None:
		"""
		Load default website preset from YAML or JSON.

		Args:
			preset_file: Path to preset file. If None, uses default_website_preset.yaml
						 in the same directory as this module.
		"""
		if preset_file is None:
			current_dir = Path(__file__).parent
			preset_file = current_dir / "default_website_preset.yaml"
		preset_path = Path(preset_file)
		try:
			data = load_preset_file(preset_path)
			self.initialize(preset=data)
		except FileNotFoundError:
			raise
		except (json.JSONDecodeError, ValueError, IOError) as e:
			raise ValueError(f"Failed to load preset from {preset_file}: {e}") from e

	def _normalize_url(self, url: str) -> str:
		"""Normalize URL key format for consistent lookups."""
		key = url.strip().lower().rstrip("/")
		for prefix in ("https://", "http://"):
			if key.startswith(prefix):
				key = key[len(prefix):].lstrip("/")
				break
		if not key.startswith("www."):
			key = "www." + key
		return key

	@log_tool_call
	def visit_website(self, url: str) -> str:
		"""Fetch and return the text content of a webpage by URL."""
		self.initialize()
		websites = self.database.get("websites", {})
		if not websites:
			return "no website found"

		key = self._normalize_url(url)
		if key in websites:
			return websites[key]
		for existing, content in websites.items():
			if str(existing).lower().rstrip("/") == key:
				return content
		return "no website found"

	@log_tool_call
	def post_website(self, url: str, content: str) -> str:
		"""Post website by appending/updating content for a URL."""
		self.initialize()
		key = self._normalize_url(url)
		if self.database["websites"].get(key):
			self.database["websites"][key] += "\n" + str(content)
		else:
			self.database["websites"][key] = str(content)
		return str({"ok": True, "url": key, "content": content})

	@log_tool_call
	def get_current_date(self) -> str:
		"""Get the current date. Returns the date in YYYY-MM-DD format."""
		if self.current_day:
			return self.current_day
		from datetime import date
		return date.today().isoformat()		

	def reset(self) -> None:
		"""Reset website state and reload original preset if available."""
		saved_preset = copy.deepcopy(self._preset_snapshot) if self._preset_snapshot else None
		super().reset()
		self.initialize(preset=saved_preset)
