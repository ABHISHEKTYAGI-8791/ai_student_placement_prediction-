"""Student pages: dashboard, profile, skill gap, simulator, career guide, history, report."""
from datetime import timedelta

from flask import Blueprint, Response, current_app, flash, redirect, render_template, request, url_for
from sqlalchemy.exc import SQLAlchemyError

from extensions import db
from database.models import Prediction, StudentProfile
from ml import insights, predict
from ml.features import EXTRA_PROFILE_SPECS, FEATURE_SPECS
from services import prediction_service
from utils.auth import current_user, student_required
from utils.report_pdf import build_report_pdf
from utils.validation import NUMERIC_PROFILE_FIELDS, graduation_years, validate_profile

student_bp = Blueprint("student", __name__)

# Fields the What-If simulator lets the student change (the 8 requested + a few more that the model uses)
SIMULATOR_FIELDS = ["cgpa", "projects", "internships", "certifications", "hackathons", "backlogs",
                    "technical_skill", "communication", "dsa_skill", "aptitude", "problem_solving", "interview_skill"]


def get_profile(user):
    """Every student has exactly one profile row; create it if something went wrong earlier."""
    profile = user.profile
    if profile is None:
        profile = StudentProfile(user_id=user.id)
        db.session.add(profile)
        db.session.commit()
    return profile


# ------------------------------------------------------------------ dashboard
@student_bp.route("/dashboard")
@student_required
def dashboard():
    user = current_user()
    profile = get_profile(user)
    latest = prediction_service.latest_prediction(user.id)
    ready = profile.is_ready_for_prediction()
    p = profile.as_dict()
    strength = insights.profile_strength(p) if ready else None
    cards = {
        "probability": latest.probability if latest else None,
        "status": latest.status if latest else None,
        "risk": latest.risk_level if latest else None,
        "strength": strength,
        "strength_label": insights.strength_label(strength) if strength is not None else None,
        "skill_score": insights.skill_score(p) if ready else None,
    }
    stale = bool(latest and profile.updated_at and profile.updated_at > latest.created_at + timedelta(seconds=2))
    chart_data = prediction_service.build_dashboard_data(profile, latest) if ready else None
    return render_template("dashboard.html", profile=profile, latest=latest, cards=cards, ready=ready,
                           stale=stale, chart_data=chart_data, completion=profile.completion_percent())


# ------------------------------------------------------------------ profile
@student_bp.route("/profile")
@student_required
def profile():
    user = current_user()
    prof = get_profile(user)
    return render_template("profile.html", profile=prof, completion=prof.completion_percent(),
                           skills_list=[s.strip() for s in (prof.programming_skills or "").split(",") if s.strip()])


@student_bp.route("/profile/edit", methods=["GET", "POST"])
@student_required
def edit_profile():
    user = current_user()
    prof = get_profile(user)
    cfg = current_app.config
    errors = {}
    if request.method == "POST":
        values, errors = validate_profile(request.form, cfg["DEPARTMENTS"], cfg["GENDERS"])
        if not errors:
            try:
                user.name = values.pop("name")
                for key, value in values.items():
                    setattr(prof, key, value)
                db.session.commit()
            except SQLAlchemyError:
                db.session.rollback()
                flash("Your changes could not be saved because of a database problem. Please try again.", "danger")
            else:
                flash("Profile saved successfully.", "success")
                if prof.is_ready_for_prediction():
                    return redirect(url_for("prediction.index"))
                return redirect(url_for("student.profile"))
        else:
            flash("Please fix the highlighted fields.", "danger")
        form_values = request.form          # show what the user typed
    else:
        form_values = {"name": user.name, "phone": prof.phone or "", "gender": prof.gender or "",
                       "department": prof.department or "", "graduation_year": prof.graduation_year or "",
                       "programming_skills": prof.programming_skills or ""}
        for key in NUMERIC_PROFILE_FIELDS:
            v = getattr(prof, key)
            form_values[key] = "" if v is None else v
    specs = {**FEATURE_SPECS, **EXTRA_PROFILE_SPECS}
    return render_template("profile_edit.html", form=form_values, errors=errors, specs=specs, user=user,
                           departments=cfg["DEPARTMENTS"], genders=cfg["GENDERS"], years=graduation_years())


# ------------------------------------------------------------------ skill gap
SKILL_KEYS = [k for k, _, _ in insights.SKILLS]


@student_bp.route("/skill-gap")
@student_required
def skill_gap():
    profile = get_profile(current_user())
    p = profile.as_dict()
    missing = [EXTRA_PROFILE_SPECS.get(k, FEATURE_SPECS.get(k))["label"] for k in SKILL_KEYS if p.get(k) is None]
    if missing:
        return render_template("skill_gap.html", missing=missing, analysis=None)
    analysis = insights.skill_gap_analysis(p, prediction_service.get_placed_p75())
    return render_template("skill_gap.html", missing=[], analysis=analysis,
                           score=insights.skill_score(p), placed_dataset=predict.get_meta_or_none() is not None)


# ------------------------------------------------------------------ simulator
@student_bp.route("/simulator")
@student_required
def simulator():
    profile = get_profile(current_user())
    if not profile.is_ready_for_prediction():
        return render_template("simulator.html", state="incomplete", missing=profile.missing_features())
    if not predict.is_ready():
        return render_template("simulator.html", state="no_model")
    features = profile.features()
    current = predict.predict_one(features)
    fields = []
    for key in SIMULATOR_FIELDS:
        spec = FEATURE_SPECS[key]
        fields.append({"key": key, "label": spec["label"], "min": spec["min"], "max": spec["max"], "step": spec["step"],
                       "value": features[key], "group": spec["group"]})
    return render_template("simulator.html", state="ready", fields=fields, current=current)


# ------------------------------------------------------------------ career guide
@student_bp.route("/career-guide")
@student_required
def career_guide():
    profile = get_profile(current_user())
    if not profile.is_ready_for_prediction():
        return render_template("career_guide.html", ready=False, missing=profile.missing_features())
    p = profile.as_dict()
    recs = insights.build_recommendations(p)
    if predict.is_ready():
        prediction_service.attach_impacts(recs, profile.features())
    return render_template("career_guide.html", ready=True, recs=recs, careers=insights.career_matches(p, top_n=4))


# ------------------------------------------------------------------ history (list)
@student_bp.route("/history")
@student_required
def history():
    user = current_user()
    rows = prediction_service.user_predictions(user.id)
    items = [{"p": r, "summary": prediction_service.input_summary(r.inputs)} for r in rows]
    trend = {"labels": [r.created_at.strftime("%d %b %H:%M") for r in reversed(rows)],
             "values": [r.probability for r in reversed(rows)]}
    return render_template("history.html", items=items, trend=trend)


# ------------------------------------------------------------------ report
def _report_for(prediction):
    user = current_user()
    return prediction_service.build_report_context(user, get_profile(user), prediction)


@student_bp.route("/report")
@student_required
def report_latest():
    latest = prediction_service.latest_prediction(current_user().id)
    if latest is None:
        return render_template("report.html", ctx=None)
    return render_template("report.html", ctx=_report_for(latest))


@student_bp.route("/report/<int:prediction_id>")
@student_required
def report(prediction_id):
    prediction = Prediction.query.filter_by(id=prediction_id, user_id=current_user().id).first_or_404()
    return render_template("report.html", ctx=_report_for(prediction))


@student_bp.route("/report/<int:prediction_id>/pdf")
@student_required
def report_pdf(prediction_id):
    prediction = Prediction.query.filter_by(id=prediction_id, user_id=current_user().id).first_or_404()
    try:
        pdf = build_report_pdf(_report_for(prediction))
    except Exception:  # noqa: BLE001 - e.g. reportlab missing
        current_app.logger.exception("PDF generation failed")
        flash("The PDF could not be generated. Use the Print button and choose 'Save as PDF' instead.", "warning")
        return redirect(url_for("student.report", prediction_id=prediction_id))
    return Response(pdf, mimetype="application/pdf",
                    headers={"Content-Disposition": f"attachment; filename=placement_report_{prediction.id}.pdf"})
