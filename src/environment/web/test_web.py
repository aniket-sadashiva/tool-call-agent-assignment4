"""Test suite for Website mock environment."""

import unittest
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from src.environment.web.web import Website


class TestWebsite(unittest.TestCase):
    """Test suite for Website environment."""

    def setUp(self):
        self.website = Website(app_name="test_website")
        self.website.initialize()

    def tearDown(self):
        default_path = f"{self.website.app_name}_data.json"
        if os.path.exists(default_path):
            os.remove(default_path)

    def test_post_website_and_visit(self):
        result = self.website.post_website("www.example.com", "hello world")
        self.assertIn("'ok': True", result)
        self.assertEqual(self.website.visit_website("example.com"), "hello world")

    def test_visit_website_normalizes_protocol(self):
        self.website.post_website("www.example.com", "normalized")
        self.assertEqual(self.website.visit_website("https://example.com/"), "normalized")

    def test_visit_website_not_found(self):
        result = self.website.visit_website("www.missing.com")
        self.assertEqual(result, "no website found")


if __name__ == "__main__":
    unittest.main()
