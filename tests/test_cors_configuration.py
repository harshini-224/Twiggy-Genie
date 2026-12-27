import os
import unittest
from unittest.mock import patch

from fastapi.middleware.cors import CORSMiddleware

from app.main import app, configured_cors_origins, parse_cors_origins


class TestCorsConfiguration(unittest.TestCase):
    def test_unset_environment_keeps_localhost_development_origins(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                configured_cors_origins(),
                ["http://127.0.0.1:5500", "http://localhost:5500"],
            )

    def test_production_origins_are_comma_separated_and_trimmed(self):
        with patch.dict(
            os.environ,
            {"CORS_ORIGINS": " https://frontend-one.onrender.com,https://preview.example.com/ "},
            clear=True,
        ):
            self.assertEqual(
                configured_cors_origins(),
                ["https://frontend-one.onrender.com", "https://preview.example.com"],
            )

    def test_wildcard_origin_is_rejected_with_credentials_configuration(self):
        with self.assertRaisesRegex(ValueError, "credentials are enabled"):
            parse_cors_origins("https://frontend.example.com,*")

    def test_fastapi_cors_keeps_credentials_methods_and_headers_enabled(self):
        middleware = next(item for item in app.user_middleware if item.cls is CORSMiddleware)
        self.assertTrue(middleware.kwargs["allow_credentials"])
        self.assertEqual(middleware.kwargs["allow_methods"], ["*"])
        self.assertEqual(middleware.kwargs["allow_headers"], ["*"])
        self.assertNotIn("*", middleware.kwargs["allow_origins"])


if __name__ == "__main__":
    unittest.main()
