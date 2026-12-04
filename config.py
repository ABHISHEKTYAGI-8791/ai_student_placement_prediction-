"""Application configuration. Every value can be overridden with an environment variable."""
import os
import secrets

# Load variables from a local .env file (if present) into the environment, e.g. GEMINI_API_KEY
# for the AI Career Assistant. Real environment variables always take priority (override=False) and
# nothing here ever hard-codes a key. This import must happen before Config reads any os.environ
# value below, which is why it lives at the very top of this module.
try:
    from dotenv import load_dotenv
    load_dotenv(override=False)
except ImportError:
    # python-dotenv isn't installed - .env files won't be auto-loaded, but real environment
    # variables (set in PowerShell/the OS) still work normally. See requirements.txt.
    pass

from ml.paths import DEFAULT_DATASET, INSTANCE_DIR, UPLOAD_DIR


def _load_secret_key():
    """Use SECRET_KEY from the environment, otherwise create one once and keep it in instance/secret.key."""
    env_key = os.environ.get("SECRET_KEY")
    if env_key:
        return env_key
    INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    key_file = INSTANCE_DIR / "secret.key"
    if key_file.exists():
        return key_file.read_text(encoding="utf-8").strip()
    key = secrets.token_hex(32)
    key_file.write_text(key, encoding="utf-8")
    return key


def _database_uri():
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        return "sqlite:///" + (INSTANCE_DIR / "placement.db").as_posix()
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


class Config:
    APP_NAME = "AI-Based Student Placement Prediction and Career Recommendation System"
    APP_SHORT_NAME = "PlacementAI"

    SECRET_KEY = _load_secret_key()
    SQLALCHEMY_DATABASE_URI = _database_uri()
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # Sessions / cookies
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.environ.get("SESSION_COOKIE_SECURE", "1" if os.environ.get("RENDER") else "0") == "1"
    PERMANENT_SESSION_LIFETIME = 60 * 60 * 8        # 8 hours

    # Uploads
    MAX_CONTENT_LENGTH = 5 * 1024 * 1024            # 5 MB CSV limit
    UPLOAD_FOLDER = str(UPLOAD_DIR)
    DEFAULT_DATASET_PATH = str(DEFAULT_DATASET)

    # Local demo accounts (change these before showing the project to anyone else!)
    ADMIN_NAME = os.environ.get("ADMIN_NAME", "System Administrator")
    ADMIN_EMAIL = os.environ.get("ADMIN_EMAIL", "admin@placement.local")
    ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "Admin@123")
    DEMO_STUDENT_EMAIL = "student@demo.com"
    DEMO_STUDENT_PASSWORD = "Student@123"
    SEED_DEMO_DATA = os.environ.get("SEED_DEMO_DATA", "1") == "1"   # set to 0 to start with no demo students

    DEPARTMENTS = [
        "Computer Science & Engineering", "Artificial Intelligence & Machine Learning", "Information Technology",
        "Data Science", "Electronics & Communication", "Electrical Engineering", "Mechanical Engineering",
        "Civil Engineering", "Other",
    ]
    GENDERS = ["Male", "Female", "Other", "Prefer not to say"]
