"""Business logic around predictions: create/store them and build the data shown on the pages."""
import json
from datetime import datetime

from extensions import db
from database.models import Prediction
from ml import insights, predict
from ml.features import FEATURE_SPECS, FEATURES, format_value


def get_placed_p75():
    meta = predict.get_meta_or_none()
    return (meta or {}).get("placed_p75")


def attach_impacts(recommendations, features):
    """
    For every recommendation that has a concrete target, ask the ML model how many percentage points
    that single improvement is worth (a model estimate, not a promise).
    """
    targets = {r["feature"]: r["target"] for r in recommendations
               if r.get("feature") and r.get("target") is not None and r["feature"] in FEATURE_SPECS}
    gains = predict.probability_gains(features, targets) if targets else {}
    for r in recommendations:
        gain = gains.get(r.get("feature"))
        r["impact"] = gain if gain is not None and gain > 0 else None
    return recommendations


def create_prediction(user, profile, when=None, overrides=None):
    """
    Run the model on the student's profile and store the result. Returns the Prediction row.
    `overrides` (dict) lets the demo seeder record what an EARLIER version of a profile looked like.
    """
    features = {**profile.features(), **(overrides or {})}
    result = predict.predict_with_explanation(features)
    recs = attach_impacts(insights.build_recommendations({**profile.as_dict(), **(overrides or {})}), features)
    row = Prediction(
        user_id=user.id, created_at=when or datetime.now(), model_name=result["model_name"],
        probability=result["probability"], predicted_placed=result["predicted_placed"],
        risk_level=result["risk_level"], input_json=json.dumps(features),
        factors_json=json.dumps(result["factors"]), recommendations_json=json.dumps(recs),
    )
    db.session.add(row)
    db.session.commit()
    return row


def latest_prediction(user_id):
    return Prediction.query.filter_by(user_id=user_id).order_by(Prediction.created_at.desc(), Prediction.id.desc()).first()


def user_predictions(user_id):
    return Prediction.query.filter_by(user_id=user_id).order_by(Prediction.created_at.desc(), Prediction.id.desc()).all()


def input_summary(inputs):
    """Short text used in history tables, e.g. 'CGPA 7.3 | Projects 2 | Internships 1'."""
    return f"CGPA {format_value('cgpa', inputs.get('cgpa'))} | Projects {inputs.get('projects')} | Internships {inputs.get('internships')}"


def input_rows(inputs):
    """Grouped rows for the 'input profile' table."""
    groups = {}
    for key in FEATURES:
        spec = FEATURE_SPECS[key]
        groups.setdefault(spec["group"], []).append({"label": spec["label"], "value": format_value(key, inputs.get(key))})
    return groups


# ------------------------------------------------------------------ dashboard
def build_dashboard_data(profile, prediction):
    """Everything the dashboard charts need, as one JSON-friendly dict."""
    meta = predict.get_meta_or_none() or {}
    placed_means = meta.get("placed_means", {})
    p = profile.as_dict()
    targets = insights.skill_targets(get_placed_p75())
    skills = [{"name": name, "current": p.get(key) or 0, "target": targets[stat_key]}
              for key, name, stat_key in insights.SKILLS]

    def val(key):
        return p.get(key) or 0

    history = list(reversed(user_predictions(profile.user_id)))[-8:]
    return {
        "academic": {"labels": ["CGPA (x10)", "10th %", "12th %", "Attendance %"],
                     "values": [round(val("cgpa") * 10, 1), val("tenth_percentage"), val("twelfth_percentage"), val("attendance")]},
        "skills": {"labels": [s["name"] for s in skills], "current": [s["current"] for s in skills],
                   "target": [s["target"] for s in skills]},
        "experience": {"labels": ["Internships", "Projects", "Certifications", "Hackathons"],
                       "yours": [val("internships"), val("projects"), val("certifications"), val("hackathons")],
                       "placed_avg": [round(placed_means.get(k, 0), 1) for k in ("internships", "projects", "certifications", "hackathons")]},
        "probability": prediction.probability if prediction else None,
        "history": {"labels": [h.created_at.strftime("%d %b") for h in history], "values": [h.probability for h in history]},
    }


# ------------------------------------------------------------------ report
def build_report_context(user, profile, prediction):
    """All data for the printable report and the PDF (same content for both)."""
    inputs = prediction.inputs
    profile_dict = dict(inputs)
    profile_dict["programming_rating"] = profile.programming_rating if profile else None
    gap = insights.skill_gap_analysis(profile_dict, get_placed_p75())
    return {
        "student": {"name": user.name, "email": user.email, "phone": profile.phone if profile else None,
                    "gender": profile.gender if profile else None, "department": profile.department if profile else None,
                    "graduation_year": profile.graduation_year if profile else None,
                    "programming_skills": profile.programming_skills if profile else None},
        "prediction": prediction,
        "input_groups": input_rows(inputs),
        "factors": prediction.factors,
        "recommendations": prediction.recommendations,
        "skill_gap": gap,
        "careers": insights.career_matches(profile_dict),
        "generated_at": datetime.now(),
    }
