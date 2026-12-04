"""Running predictions, prediction detail/delete, and the JSON REST API (/api/predict, /api/simulate)."""
from flask import Blueprint, flash, jsonify, redirect, render_template, request, url_for
from sqlalchemy.exc import SQLAlchemyError

from extensions import db
from database.models import Prediction, User
from ml import insights, predict
from ml.features import FEATURE_SPECS, parse_features, parse_value
from routes.student import SIMULATOR_FIELDS, get_profile
from services import prediction_service
from utils.auth import current_user, login_required, student_required

prediction_bp = Blueprint("prediction", __name__)

DISCLAIMER = ("This is a machine-learning estimate based on a synthetic demonstration dataset. "
              "It is NOT a guarantee of any real placement outcome.")


# ------------------------------------------------------------------ run a prediction
@prediction_bp.route("/prediction")
@student_required
def index():
    profile = get_profile(current_user())
    latest = prediction_service.latest_prediction(current_user().id)
    missing = [FEATURE_SPECS[f]["label"] for f in profile.missing_features()]
    inputs = prediction_service.input_rows(profile.features()) if not missing else None
    return render_template("prediction.html", profile=profile, missing=missing, inputs=inputs, latest=latest,
                           meta=predict.get_meta_or_none())


@prediction_bp.route("/prediction/run", methods=["POST"])
@student_required
def run():
    user = current_user()
    profile = get_profile(user)
    if not profile.is_ready_for_prediction():
        flash("Complete all academic, skill and experience fields in your profile first.", "warning")
        return redirect(url_for("student.edit_profile"))
    if not predict.is_ready():
        flash("The prediction model is not available right now. Please ask the administrator to train it.", "danger")
        return redirect(url_for("prediction.index"))
    try:
        row = prediction_service.create_prediction(user, profile)
    except predict.ModelNotAvailableError as exc:
        flash(str(exc), "danger")
        return redirect(url_for("prediction.index"))
    except SQLAlchemyError:
        db.session.rollback()
        flash("The prediction could not be saved because of a database problem. Please try again.", "danger")
        return redirect(url_for("prediction.index"))
    flash("Prediction complete. Remember: it is an ML estimate, not a guarantee.", "success")
    return redirect(url_for("prediction.detail", prediction_id=row.id))


# ------------------------------------------------------------------ detail / delete
def render_detail(prediction, admin_view=False):
    owner = db.session.get(User, prediction.user_id)
    inputs = prediction.inputs
    profile_dict = dict(inputs)
    profile = owner.profile if owner else None
    profile_dict["programming_rating"] = profile.programming_rating if profile else None
    return render_template(
        "prediction_detail.html", p=prediction, owner=owner, admin_view=admin_view,
        input_groups=prediction_service.input_rows(inputs), factors=prediction.factors,
        recs=prediction.recommendations, careers=insights.career_matches(profile_dict), disclaimer=DISCLAIMER)


@prediction_bp.route("/prediction/<int:prediction_id>")
@student_required
def detail(prediction_id):
    prediction = Prediction.query.filter_by(id=prediction_id, user_id=current_user().id).first_or_404()
    return render_detail(prediction)


@prediction_bp.route("/prediction/<int:prediction_id>/delete", methods=["POST"])
@student_required
def delete(prediction_id):
    prediction = Prediction.query.filter_by(id=prediction_id, user_id=current_user().id).first_or_404()
    try:
        db.session.delete(prediction)
        db.session.commit()
        flash("Prediction deleted from your history.", "success")
    except SQLAlchemyError:
        db.session.rollback()
        flash("Could not delete the prediction. Please try again.", "danger")
    return redirect(url_for("student.history"))


@prediction_bp.route("/history/clear", methods=["POST"])
@student_required
def clear_history():
    try:
        count = Prediction.query.filter_by(user_id=current_user().id).delete()
        db.session.commit()
        flash(f"Deleted {count} prediction(s) from your history.", "success")
    except SQLAlchemyError:
        db.session.rollback()
        flash("Could not clear your history. Please try again.", "danger")
    return redirect(url_for("student.history"))


# ------------------------------------------------------------------ REST API
def _json_body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


@prediction_bp.route("/api/predict", methods=["POST"])
@login_required
def api_predict():
    """
    POST JSON with the 15 feature values -> probability, status, risk level and explanation.
    Nothing is stored. Requires a logged-in session and the X-CSRFToken header.
    """
    data = _json_body()
    if data is None:
        return jsonify({"error": "Send a JSON object with the 15 feature values."}), 400
    values, errors = parse_features(data)
    if errors:
        return jsonify({"error": "Some values are invalid.", "fields": errors}), 400
    try:
        result = predict.predict_with_explanation(values)
    except predict.ModelNotAvailableError as exc:
        return jsonify({"error": str(exc)}), 503
    return jsonify({"prediction": result, "disclaimer": DISCLAIMER})


@prediction_bp.route("/api/simulate", methods=["POST"])
@student_required
def api_simulate():
    """
    POST {"changes": {"cgpa": 8.2, "projects": 4, ...}} -> current vs simulated probability for the
    logged-in student's saved profile. Nothing is stored.
    """
    data = _json_body()
    changes = (data or {}).get("changes")
    if not isinstance(changes, dict) or not changes:
        return jsonify({"error": "Send a JSON object like {\"changes\": {\"cgpa\": 8.2}}."}), 400
    unknown = [k for k in changes if k not in SIMULATOR_FIELDS]
    if unknown:
        return jsonify({"error": f"These fields cannot be simulated: {', '.join(unknown)}."}), 400
    clean, errors = {}, {}
    for key, raw in changes.items():
        value, err = parse_value(key, raw)
        if err:
            errors[key] = err
        else:
            clean[key] = value
    if errors:
        return jsonify({"error": "Some values are invalid.", "fields": errors}), 400
    profile = get_profile(current_user())
    if not profile.is_ready_for_prediction():
        return jsonify({"error": "Complete your profile before using the simulator."}), 409
    try:
        result = predict.simulate(profile.features(), clean)
    except predict.ModelNotAvailableError as exc:
        return jsonify({"error": str(exc)}), 503
    result["disclaimer"] = ("Simulated values show how the ML model's estimate reacts to a changed profile. "
                            "They do not guarantee any real placement outcome.")
    return jsonify(result)
