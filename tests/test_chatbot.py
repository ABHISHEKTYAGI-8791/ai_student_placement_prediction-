"""
Smoke tests for the AI Career Assistant chatbot feature.

Run from the project root:
    python -m unittest tests.test_chatbot -v

These tests never make a real network call: the "not configured" path is tested by making sure
GEMINI_API_KEY is unset, and the "happy path" is tested by mocking services.chatbot_service.ask_ai so
no API key or internet connection is required to run the suite.
"""
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class ChatbotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.mkdtemp(prefix="placementai_chatbot_test_")
        os.environ["SECRET_KEY"] = "test-secret-key"
        os.environ.pop("GEMINI_API_KEY", None)  # start unconfigured
        from app import create_app
        cls.app = create_app({
            "TESTING": True,
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{cls.tmp_dir}/test.db",
            "SEED_DEMO_DATA": True,
        })
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)
        os.environ.pop("GEMINI_API_KEY", None)

    def setUp(self):
        with self.client.session_transaction() as sess:
            sess.clear()

    def _csrf(self, html):
        m = re.search(r'name="csrf_token" value="([^"]+)"', html)
        return m.group(1) if m else None

    def _login_student(self):
        resp = self.client.get("/login")
        token = self._csrf(resp.get_data(as_text=True))
        self.client.post("/login", data={
            "csrf_token": token, "email": "student@demo.com", "password": "Student@123"})

    def test_chat_page_requires_login(self):
        resp = self.client.get("/career-assistant")
        self.assertEqual(resp.status_code, 302)

    def test_chat_page_loads_for_student(self):
        self._login_student()
        resp = self.client.get("/career-assistant")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"AI Career Assistant", resp.data)

    def test_chat_api_without_key_returns_friendly_error(self):
        os.environ.pop("GEMINI_API_KEY", None)
        self._login_student()
        token = self._csrf(self.client.get("/career-assistant").get_data(as_text=True))
        resp = self.client.post("/api/chat", data=json.dumps({"message": "How can I improve?"}),
                                content_type="application/json", headers={"X-CSRFToken": token})
        self.assertEqual(resp.status_code, 503)
        self.assertIn("GEMINI_API_KEY", resp.get_json()["error"])

    def test_chat_api_rejects_empty_message(self):
        os.environ["GEMINI_API_KEY"] = "AIzaTestKeyForUnitTestsOnly1234567890"
        self._login_student()
        token = self._csrf(self.client.get("/career-assistant").get_data(as_text=True))
        resp = self.client.post("/api/chat", data=json.dumps({"message": "   "}),
                                content_type="application/json", headers={"X-CSRFToken": token})
        self.assertEqual(resp.status_code, 400)

    def test_chat_api_uses_student_data_and_returns_reply(self):
        os.environ["GEMINI_API_KEY"] = "AIzaTestKeyForUnitTestsOnly1234567890"
        self._login_student()
        token = self._csrf(self.client.get("/career-assistant").get_data(as_text=True))

        captured = {}

        def fake_ask_ai(system_prompt, messages):
            captured["system_prompt"] = system_prompt
            captured["messages"] = messages
            return "Mocked personalised advice."

        with patch("services.chatbot_service.ask_ai", fake_ask_ai):
            resp = self.client.post("/api/chat", data=json.dumps({"message": "What should I improve?"}),
                                    content_type="application/json", headers={"X-CSRFToken": token})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["reply"], "Mocked personalised advice.")
        # the system prompt must be built from the logged-in student's own data
        self.assertIn("CGPA", captured["system_prompt"])
        self.assertIn("placement prediction", captured["system_prompt"].lower())


if __name__ == "__main__":
    unittest.main()
