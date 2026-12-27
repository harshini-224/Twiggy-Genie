import subprocess
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_JS = REPO_ROOT / "frontend" / "config.js"
APP_JS = REPO_ROOT / "frontend" / "app.js"
INDEX_HTML = REPO_ROOT / "frontend" / "index.html"


class TestFrontendApiConfiguration(unittest.TestCase):
    def test_local_default_and_configured_api_base_are_used(self):
        harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const context = { window: {}, Object, String };
vm.runInNewContext(fs.readFileSync(process.argv[1], "utf8"), context);
assert.strictEqual(context.window.TWIGGY_CONFIG.API_BASE_URL, "http://127.0.0.1:8000");
context.window.TWIGGY_CONFIG.API_BASE_URL = "https://backend.example.onrender.com/";
assert.strictEqual(context.window.TWIGGY_CONFIG.API_BASE_URL, "https://backend.example.onrender.com/");
"""
        result = subprocess.run(
            ["node", "-e", harness, str(CONFIG_JS)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        app_source = APP_JS.read_text(encoding="utf-8")
        html_source = INDEX_HTML.read_text(encoding="utf-8")
        self.assertIn('globalThis.TWIGGY_CONFIG?.API_BASE_URL', app_source)
        self.assertNotIn('const API_BASE = "http://127.0.0.1:8000"', app_source)
        self.assertLess(html_source.index('src="config.js"'), html_source.index('src="app.js"'))
        self.assertIn('fetch(`${API_BASE}/api/agent/chat`', app_source)


if __name__ == "__main__":
    unittest.main()
