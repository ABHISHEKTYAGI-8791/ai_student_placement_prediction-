"""
Minimal smoke tests using Python's built-in unittest + Flask's test client (no pytest needed).

Run from the project root:
    python -m unittest tests.test_app -v
"""
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class PlacementAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.mkdtemp(prefix="placementai_test_")
        os.environ["SECRET_KEY"] = "test-secret-key"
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

    def setUp(self):
        # Each test starts from a clean (logged-out) session so tests can run in any order.
        with self.client.session_transaction() as sess:
            sess.clear()

    def _csrf(self, html):
        import re
        m = re.search(r'name="csrf_token" value="([^"]+)"', html)
        return m.group(1) if m else None

    def test_home_page_loads(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"PlacementAI", resp.data)

    def test_student_login_and_dashboard(self):
        resp = self.client.get("/login")
        token = self._csrf(resp.get_data(as_text=True))
        resp = self.client.post("/login", data={
            "csrf_token": token, "email": "student@demo.com", "password": "Student@123"})
        self.assertEqual(resp.status_code, 302)
        resp = self.client.get("/dashboard")
        self.assertEqual(resp.status_code, 200)

    def test_admin_area_blocked_for_anonymous_visitors(self):
        # Not logged in at all -> redirected to the admin login page, not a 403.
        resp = self.client.get("/admin/")
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/admin/login", resp.headers.get("Location", ""))

    def test_admin_area_blocked_for_students(self):
        resp = self.client.get("/login")
        token = self._csrf(resp.get_data(as_text=True))
        self.client.post("/login", data={
            "csrf_token": token, "email": "student@demo.com", "password": "Student@123"})
        # Logged in, but as a student -> 403 Forbidden.
        resp = self.client.get("/admin/")
        self.assertEqual(resp.status_code, 403)

    def test_admin_login_and_models_page(self):
        resp = self.client.get("/admin/login")
        token = self._csrf(resp.get_data(as_text=True))
        resp = self.client.post("/admin/login", data={
            "csrf_token": token, "email": "admin@placement.local", "password": "Admin@123"})
        self.assertEqual(resp.status_code, 302)
        resp = self.client.get("/admin/models")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Logistic Regression", resp.data)

    def test_health_endpoint(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["status"], "ok")


if __name__ == "__main__":
    unittest.main()
