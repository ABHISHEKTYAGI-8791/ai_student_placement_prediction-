"""
Database tables (SQLAlchemy).

    User ──1:1── StudentProfile
      │
      ├──1:N── Prediction
      └──1:N── Dataset (uploaded_by) ──1:N── ModelEvaluation
"""
import json
from datetime import datetime
from extensions import db

from werkzeug.security import check_password_hash, generate_password_hash

from extensions import db
from ml.features import FEATURES
from ml.paths import BASE_DIR


class User(db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(80), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)      # never the plain password
    role = db.Column(db.String(20), nullable=False, default="student")   # "student" or "admin"
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.now)
    last_login = db.Column(db.DateTime)

    profile = db.relationship("StudentProfile", backref="user", uselist=False, cascade="all, delete-orphan")
    predictions = db.relationship("Prediction", backref="user", cascade="all, delete-orphan")

    def set_password(self, raw_password):
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password):
        return check_password_hash(self.password_hash, raw_password)

    @property
    def is_admin(self):
        return self.role == "admin"

    @property
    def initials(self):
        parts = [p for p in self.name.split() if p]
        return "".join(p[0] for p in parts[:2]).upper() or "U"


class StudentProfile(db.Model):
    __tablename__ = "student_profiles"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), unique=True, nullable=False)

    # Personal
    phone = db.Column(db.String(20))
    gender = db.Column(db.String(20))
    department = db.Column(db.String(80))
    graduation_year = db.Column(db.Integer)
    # Academic
    cgpa = db.Column(db.Float)
    tenth_percentage = db.Column(db.Float)
    twelfth_percentage = db.Column(db.Float)
    backlogs = db.Column(db.Integer)
    attendance = db.Column(db.Float)
    # Skills
    programming_skills = db.Column(db.String(255))      # free text, e.g. "Python, Java, SQL"
    programming_rating = db.Column(db.Integer)
    technical_skill = db.Column(db.Integer)
    communication = db.Column(db.Integer)
    aptitude = db.Column(db.Integer)
    dsa_skill = db.Column(db.Integer)
    problem_solving = db.Column(db.Integer)
    interview_skill = db.Column(db.Integer)
    # Experience
    internships = db.Column(db.Integer)
    projects = db.Column(db.Integer)
    certifications = db.Column(db.Integer)
    hackathons = db.Column(db.Integer)
    work_experience_months = db.Column(db.Integer)

    updated_at = db.Column(db.DateTime, nullable=False, default=datetime.now, onupdate=datetime.now)

    # Fields that count towards "profile completion"
    COMPLETION_FIELDS = [
        "phone", "gender", "department", "graduation_year", "cgpa", "tenth_percentage", "twelfth_percentage",
        "backlogs", "attendance", "programming_skills", "programming_rating", "technical_skill", "communication",
        "aptitude", "dsa_skill", "problem_solving", "interview_skill", "internships", "projects",
        "certifications", "hackathons", "work_experience_months",
    ]

    def completion_percent(self):
        filled = 0
        for field in self.COMPLETION_FIELDS:
            value = getattr(self, field)
            if value is not None and str(value).strip() != "":
                filled += 1
        return round(filled / len(self.COMPLETION_FIELDS) * 100)

    def is_ready_for_prediction(self):
        return all(getattr(self, f) is not None for f in FEATURES)

    def missing_features(self):
        return [f for f in FEATURES if getattr(self, f) is None]

    def features(self):
        """The 15 model inputs as a dict (None where the student has not filled them in)."""
        return {f: getattr(self, f) for f in FEATURES}

    def as_dict(self):
        """Everything the insight helpers need (features + programming rating)."""
        data = self.features()
        data["programming_rating"] = self.programming_rating
        return data


class Prediction(db.Model):
    __tablename__ = "predictions"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.now)
    model_name = db.Column(db.String(60), nullable=False)
    probability = db.Column(db.Float, nullable=False)            # 0-100
    predicted_placed = db.Column(db.Boolean, nullable=False)
    risk_level = db.Column(db.String(10), nullable=False)
    input_json = db.Column(db.Text, nullable=False)              # the 15 inputs at prediction time
    factors_json = db.Column(db.Text)                            # explanation (strengths / weaknesses)
    recommendations_json = db.Column(db.Text)                    # advice generated at prediction time

    @property
    def status(self):
        return "LIKELY PLACED" if self.predicted_placed else "LIKELY NOT PLACED"

    @property
    def inputs(self):
        return json.loads(self.input_json or "{}")

    @property
    def factors(self):
        return json.loads(self.factors_json or "{}")

    @property
    def recommendations(self):
        return json.loads(self.recommendations_json or "[]")


class Dataset(db.Model):
    __tablename__ = "datasets"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(150), nullable=False)
    original_filename = db.Column(db.String(200), nullable=False)
    stored_path = db.Column(db.String(300), nullable=False)      # relative to the project folder
    uploaded_by = db.Column(db.Integer, db.ForeignKey("users.id"))
    uploaded_at = db.Column(db.DateTime, nullable=False, default=datetime.now)
    n_rows = db.Column(db.Integer, nullable=False, default=0)
    n_cols = db.Column(db.Integer, nullable=False, default=0)
    n_missing = db.Column(db.Integer, nullable=False, default=0)
    n_duplicates = db.Column(db.Integer, nullable=False, default=0)
    is_active = db.Column(db.Boolean, nullable=False, default=False)     # the dataset the current models were trained on
    is_default = db.Column(db.Boolean, nullable=False, default=False)    # the bundled synthetic file
    is_synthetic = db.Column(db.Boolean, nullable=False, default=False)
    status = db.Column(db.String(20), nullable=False, default="validated")   # validated / trained

    evaluations = db.relationship("ModelEvaluation", backref="dataset")

    @property
    def abs_path(self):
        return BASE_DIR / self.stored_path


class ModelEvaluation(db.Model):
    """One row per model per training run (4 rows per run). Metrics are stored as 0-1 fractions."""
    __tablename__ = "model_evaluations"

    id = db.Column(db.Integer, primary_key=True)
    run_id = db.Column(db.String(30), nullable=False, index=True)
    dataset_id = db.Column(db.Integer, db.ForeignKey("datasets.id"))
    model_name = db.Column(db.String(60), nullable=False)
    trained_at = db.Column(db.DateTime, nullable=False, default=datetime.now)
    is_active = db.Column(db.Boolean, nullable=False, default=False)

    accuracy = db.Column(db.Float, nullable=False)
    precision = db.Column(db.Float, nullable=False)
    recall = db.Column(db.Float, nullable=False)
    f1 = db.Column(db.Float, nullable=False)
    roc_auc = db.Column(db.Float, nullable=False)
    train_accuracy = db.Column(db.Float, nullable=False)
    cv_accuracy_mean = db.Column(db.Float, nullable=False)
    cv_accuracy_std = db.Column(db.Float, nullable=False)
    cv_precision_mean = db.Column(db.Float, nullable=False)
    cv_recall_mean = db.Column(db.Float, nullable=False)
    cv_f1_mean = db.Column(db.Float, nullable=False)
    cv_f1_std = db.Column(db.Float, nullable=False)
    cv_roc_auc_mean = db.Column(db.Float, nullable=False)
    tn = db.Column(db.Integer, nullable=False)
    fp = db.Column(db.Integer, nullable=False)
    fn = db.Column(db.Integer, nullable=False)
    tp = db.Column(db.Integer, nullable=False)
    n_train = db.Column(db.Integer, nullable=False)
    n_test = db.Column(db.Integer, nullable=False)
