import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
APP_JS = REPO_ROOT / "frontend" / "app.js"
INDEX_HTML = REPO_ROOT / "frontend" / "index.html"


class TestDemoLoginFrontend(unittest.TestCase):
    def test_demo_button_uses_backend_token_and_keeps_manual_auth(self):
        html = INDEX_HTML.read_text(encoding="utf-8")
        js = APP_JS.read_text(encoding="utf-8")
        self.assertIn("Continue as Demo User", html)
        self.assertIn('onclick="continueAsDemoUser()"', html)
        self.assertIn("fetch(`${API_BASE}/api/auth/demo`, { method: \"POST\" })", js)
        self.assertIn('sessionStorage.setItem("twiggy_token", data.access_token)', js)
        self.assertIn('function getAccessToken()', js)
        self.assertIn('function changeAccessToken()', js)
        self.assertIn('addMessage("You\'re connected as a demo user.', js)


if __name__ == "__main__":
    unittest.main()
