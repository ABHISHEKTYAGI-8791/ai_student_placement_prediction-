"""First-run set-up: create tables, default admin, bundled dataset, model and (optionally) demo students."""
import random
from datetime import datetime, timedelta

import pandas as pd

from extensions import db
from database.models import StudentProfile, User
from ml import paths, predict
from ml.features import FEATURE_SPECS, FEATURES
from services import prediction_service, training_service

DEMO_STUDENT_NOW = dict(
    phone="9876543210", gender="Male", department="Computer Science & Engineering", graduation_year=2027,
    cgpa=7.3, tenth_percentage=74.0, twelfth_percentage=70.0, backlogs=0, attendance=78.0,
    programming_skills="Python, Java, SQL, HTML/CSS", programming_rating=6, technical_skill=6, communication=5,
    aptitude=6, dsa_skill=5, problem_solving=5, interview_skill=5,
    internships=1, projects=2, certifications=1, hackathons=0, work_experience_months=0,
)
# Older snapshots of the demo student (so the history page / trend chart has something to show)
DEMO_HISTORY = [
    (60, dict(cgpa=7.1, internships=0, projects=1, certifications=0, dsa_skill=4, communication=4, interview_skill=4, technical_skill=5)),
    (30, dict(cgpa=7.2, internships=0, projects=2, dsa_skill=4, interview_skill=4)),
]

DEMO_NAMES = ["Aarav Sharma", "Diya Verma", "Rohan Gupta", "Ananya Singh", "Kabir Mehta", "Ishita Jain",
              "Vihaan Agarwal", "Meera Nair", "Arjun Reddy", "Sneha Iyer", "Yash Chauhan", "Priya Patel"]


def ensure_admin(config):
    admin = User.query.filter_by(email=config["ADMIN_EMAIL"].lower()).first()
    if admin is None:
        admin = User(name=config["ADMIN_NAME"], email=config["ADMIN_EMAIL"].lower(), role="admin")
        admin.set_password(config["ADMIN_PASSWORD"])
        db.session.add(admin)
        db.session.commit()
    return admin


def _new_student(name, email, password, profile_values):
    user = User(name=name, email=email, role="student")
    user.set_password(password)
    db.session.add(user)
    db.session.flush()                      # gives the user an id
    profile = StudentProfile(user_id=user.id, **profile_values)
    db.session.add(profile)
    db.session.commit()
    return user, profile


def seed_demo_data(config):
    """Create the demo student (with 3 historic predictions) and a few synthetic classmates for the admin views."""
    if User.query.filter_by(role="student").count() > 0 or not predict.is_ready():
        return
    now = datetime.now()

    user, profile = _new_student("Demo Student", config["DEMO_STUDENT_EMAIL"], config["DEMO_STUDENT_PASSWORD"], DEMO_STUDENT_NOW)
    for days_ago, overrides in DEMO_HISTORY:
        prediction_service.create_prediction(user, profile, when=now - timedelta(days=days_ago), overrides=overrides)
    prediction_service.create_prediction(user, profile, when=now - timedelta(hours=2))

    # Extra students built from random rows of the SYNTHETIC dataset (so admin charts are not empty)
    rng = random.Random(7)
    df = pd.read_csv(paths.DEFAULT_DATASET).sample(n=len(DEMO_NAMES), random_state=7).reset_index(drop=True)
    for i, name in enumerate(DEMO_NAMES):
        row = df.iloc[i]
        # numpy numbers -> plain Python int/float (SQLite cannot bind numpy types)
        values = {k: (int(row[k]) if FEATURE_SPECS[k]["kind"] == "int" else float(row[k])) for k in FEATURES}
        tech = int(values["technical_skill"])
        values.update(
            phone=f"9{rng.randint(100000000, 999999999)}", gender=rng.choice(["Male", "Female"]),
            department=rng.choice(config["DEPARTMENTS"][:6]), graduation_year=rng.choice([2026, 2027, 2028]),
            programming_skills=rng.choice(["Python, SQL", "Java, C++", "Python, JavaScript", "C, Python, SQL", "Java, SQL, HTML/CSS"]),
            programming_rating=max(1, min(10, tech + rng.choice([-1, 0, 1]))), work_experience_months=rng.choice([0, 0, 0, 3, 6]),
        )
        email = name.lower().replace(" ", ".") + "@demo.edu"
        user, profile = _new_student(name, email, config["DEMO_STUDENT_PASSWORD"], values)
        prediction_service.create_prediction(user, profile, when=now - timedelta(days=rng.randint(1, 40), hours=rng.randint(0, 20)))


def init_app_data(app):
    """Run once at start-up inside an application context."""
    db.create_all()
    ensure_admin(app.config)
    training_service.ensure_model_ready()
    if app.config.get("SEED_DEMO_DATA"):
        try:
            seed_demo_data(app.config)
        except Exception as exc:  # noqa: BLE001
            db.session.rollback()
            print(f"[setup] WARNING: demo data could not be created: {exc}")
