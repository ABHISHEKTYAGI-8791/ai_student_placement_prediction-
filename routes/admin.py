"""Admin area (role-protected): dashboard, students, predictions, datasets, model management."""
import uuid
from collections import defaultdict

import pandas as pd
from flask import Blueprint, Response, current_app, flash, redirect, render_template, request, url_for
from sqlalchemy.exc import SQLAlchemyError
from werkzeug.utils import secure_filename

from extensions import db
from database.models import Dataset, ModelEvaluation, Prediction, StudentProfile, User
from ml import paths, predict
from ml.features import FEATURES, TARGET
from ml.preprocess import DatasetError, basic_statistics, preview_rows, read_csv_safely, validate_dataframe
from routes.prediction import render_detail
from services import training_service
from utils.auth import admin_required, current_user

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")


def latest_prediction_per_student():
    """{user_id: Prediction} using each student's most recent prediction."""
    latest = {}
    for p in Prediction.query.order_by(Prediction.created_at, Prediction.id).all():
        latest[p.user_id] = p
    return latest


# ------------------------------------------------------------------ dashboard
@admin_bp.route("/")
@admin_required
def dashboard():
    students = User.query.filter_by(role="student").all()
    profiles = {p.user_id: p for p in StudentProfile.query.all()}
    predictions = Prediction.query.order_by(Prediction.created_at.desc(), Prediction.id.desc()).all()
    latest = latest_prediction_per_student()

    cgpas = [p.cgpa for p in profiles.values() if p.cgpa is not None]
    latest_list = [p for uid, p in latest.items() if uid in {s.id for s in students}]
    probs = [p.probability for p in latest_list]
    predicted_placed = sum(1 for p in latest_list if p.predicted_placed)

    buckets = [0] * 5
    for value in probs:
        buckets[min(int(value // 20), 4)] += 1

    dept_cgpa = defaultdict(list)
    for s in students:
        prof = profiles.get(s.id)
        if prof and prof.cgpa is not None:
            dept_cgpa[prof.department or "Not set"].append(prof.cgpa)
    dept_labels = sorted(dept_cgpa)

    evaluations = training_service.latest_run_rows()
    users = {u.id: u for u in students}
    recent = [{"p": p, "user": users.get(p.user_id)} for p in predictions[:8]]

    charts = {
        "outcome": [predicted_placed, len(latest_list) - predicted_placed],
        "buckets": {"labels": ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"], "values": buckets},
        "departments": {"labels": [d.replace(" & ", " & ") for d in dept_labels],
                        "values": [round(sum(dept_cgpa[d]) / len(dept_cgpa[d]), 2) for d in dept_labels]},
        "models": {"labels": [e.model_name for e in evaluations],
                   "accuracy": [round(e.accuracy * 100, 1) for e in evaluations],
                   "f1": [round(e.f1 * 100, 1) for e in evaluations],
                   "cv_f1": [round(e.cv_f1_mean * 100, 1) for e in evaluations]},
    }
    kpis = {
        "students": len(students), "predictions": len(predictions),
        "avg_cgpa": round(sum(cgpas) / len(cgpas), 2) if cgpas else None,
        "avg_probability": round(sum(probs) / len(probs), 1) if probs else None,
        "placed": predicted_placed, "not_placed": len(latest_list) - predicted_placed,
    }
    active_eval = next((e for e in evaluations if e.is_active), None)
    return render_template("admin_dashboard.html", kpis=kpis, charts=charts, recent=recent,
                           dataset=training_service.active_dataset(), active_eval=active_eval,
                           meta=predict.get_meta_or_none())


# ------------------------------------------------------------------ students
@admin_bp.route("/students")
@admin_required
def students():
    q = request.args.get("q", "").strip().lower()
    users = User.query.filter_by(role="student").order_by(User.created_at.desc()).all()
    profiles = {p.user_id: p for p in StudentProfile.query.all()}
    latest = latest_prediction_per_student()
    rows = []
    for u in users:
        prof = profiles.get(u.id)
        haystack = " ".join([u.name, u.email, (prof.department or "") if prof else ""]).lower()
        if q and q not in haystack:
            continue
        rows.append({"user": u, "profile": prof, "latest": latest.get(u.id),
                     "completion": prof.completion_percent() if prof else 0})
    return render_template("admin_students.html", rows=rows, q=q, total=len(users))


@admin_bp.route("/students/<int:user_id>")
@admin_required
def student_detail(user_id):
    user = User.query.filter_by(id=user_id, role="student").first_or_404()
    predictions = Prediction.query.filter_by(user_id=user.id).order_by(Prediction.created_at.desc(), Prediction.id.desc()).all()
    return render_template("admin_student_detail.html", student=user, profile=user.profile, predictions=predictions,
                           completion=user.profile.completion_percent() if user.profile else 0)


# ------------------------------------------------------------------ predictions
@admin_bp.route("/predictions")
@admin_required
def predictions():
    status = request.args.get("status", "all")
    q = request.args.get("q", "").strip().lower()
    users = {u.id: u for u in User.query.all()}
    rows = []
    for p in Prediction.query.order_by(Prediction.created_at.desc(), Prediction.id.desc()).all():
        if status == "placed" and not p.predicted_placed:
            continue
        if status == "not_placed" and p.predicted_placed:
            continue
        owner = users.get(p.user_id)
        if q and (owner is None or q not in (owner.name + " " + owner.email).lower()):
            continue
        rows.append({"p": p, "user": owner})
    return render_template("admin_predictions.html", rows=rows, status=status, q=q)


@admin_bp.route("/predictions/<int:prediction_id>")
@admin_required
def prediction_detail(prediction_id):
    prediction = Prediction.query.filter_by(id=prediction_id).first_or_404()
    return render_detail(prediction, admin_view=True)


# ------------------------------------------------------------------ datasets
@admin_bp.route("/datasets")
@admin_required
def datasets():
    rows = Dataset.query.order_by(Dataset.uploaded_at.desc(), Dataset.id.desc()).all()
    return render_template("admin_datasets.html", datasets=rows, upload_report=None, required=FEATURES + [TARGET])


@admin_bp.route("/datasets/template.csv")
@admin_required
def dataset_template():
    """A CSV with the exact header and 3 example rows."""
    sample = pd.read_csv(paths.DEFAULT_DATASET).head(3) if paths.DEFAULT_DATASET.exists() else pd.DataFrame(columns=FEATURES + [TARGET])
    return Response(sample.to_csv(index=False), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=placement_dataset_template.csv"})


@admin_bp.route("/datasets/upload", methods=["POST"])
@admin_required
def upload_dataset():
    """Validate an uploaded CSV. Invalid files are rejected with a detailed list of problems - never silently accepted."""
    def reject(report):
        rows = Dataset.query.order_by(Dataset.uploaded_at.desc(), Dataset.id.desc()).all()
        return render_template("admin_datasets.html", datasets=rows, upload_report=report,
                               required=FEATURES + [TARGET]), 400

    file = request.files.get("dataset")
    if file is None or not file.filename:
        return reject({"filename": "-", "errors": ["Choose a CSV file to upload."], "warnings": []})
    original = secure_filename(file.filename) or "dataset.csv"
    if not original.lower().endswith(".csv"):
        return reject({"filename": original, "errors": ["Only .csv files are accepted."], "warnings": []})

    raw_bytes = file.read()
    try:
        frame = read_csv_safely(raw_bytes)
    except DatasetError as exc:
        return reject({"filename": original, "errors": [str(exc)], "warnings": []})
    report = validate_dataframe(frame)
    report["filename"] = original
    if not report["ok"]:
        return reject(report)

    stored_name = f"{uuid.uuid4().hex}.csv"
    (paths.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
    (paths.UPLOAD_DIR / stored_name).write_bytes(raw_bytes)
    display = request.form.get("name", "").strip()[:150] or original.rsplit(".", 1)[0]
    try:
        dataset = Dataset(name=display, original_filename=original, stored_path=f"uploads/{stored_name}",
                          uploaded_by=current_user().id, n_rows=report["n_rows"], n_cols=report["n_cols"],
                          n_missing=report["n_missing_cells"], n_duplicates=report["n_duplicates"],
                          is_synthetic=False, status="validated")
        db.session.add(dataset)
        db.session.commit()
    except SQLAlchemyError:
        db.session.rollback()
        (paths.UPLOAD_DIR / stored_name).unlink(missing_ok=True)
        return reject({"filename": original, "errors": ["The dataset could not be saved because of a database problem."], "warnings": []})
    flash(f"'{display}' passed validation ({report['n_rows']} rows). Review it below, then train the models.", "success")
    return redirect(url_for("admin.dataset_detail", dataset_id=dataset.id))


@admin_bp.route("/datasets/<int:dataset_id>")
@admin_required
def dataset_detail(dataset_id):
    dataset = db.session.get(Dataset, dataset_id) or None
    if dataset is None:
        return render_template("error.html", code=404, title="Dataset not found",
                               message="That dataset does not exist."), 404
    report, columns, rows, stats, error = None, [], [], [], None
    try:
        raw = read_csv_safely(dataset.abs_path)
        report = validate_dataframe(raw)
        columns, rows = preview_rows(raw, 10)
        stats = basic_statistics(raw)
    except DatasetError as exc:
        error = f"The stored file could not be read: {exc}"
    return render_template("admin_dataset_detail.html", dataset=dataset, report=report, columns=columns, rows=rows,
                           stats=stats, error=error)


@admin_bp.route("/datasets/<int:dataset_id>/train", methods=["POST"])
@admin_required
def train_dataset(dataset_id):
    dataset = db.session.get(Dataset, dataset_id)
    if dataset is None:
        flash("That dataset does not exist.", "danger")
        return redirect(url_for("admin.datasets"))
    return _run_training(dataset)


def _run_training(dataset):
    try:
        metrics = training_service.train_on_dataset(dataset)
    except DatasetError as exc:
        flash(str(exc), "danger")
        return redirect(url_for("admin.dataset_detail", dataset_id=dataset.id))
    except Exception:  # noqa: BLE001
        db.session.rollback()
        current_app.logger.exception("Training failed")
        flash("Training failed unexpectedly. Check the terminal for details.", "danger")
        return redirect(url_for("admin.models"))
    flash(f"Training complete on '{dataset.name}'. Active model: {metrics['active_model']}. "
          f"Compare all metrics before trusting the choice.", "success")
    return redirect(url_for("admin.models"))


@admin_bp.route("/datasets/<int:dataset_id>/delete", methods=["POST"])
@admin_required
def delete_dataset(dataset_id):
    dataset = db.session.get(Dataset, dataset_id)
    if dataset is None:
        flash("That dataset does not exist.", "danger")
    elif dataset.is_default:
        flash("The bundled demo dataset cannot be deleted.", "warning")
    elif dataset.is_active:
        flash("This dataset is used by the current models. Train on another dataset first.", "warning")
    else:
        try:
            path = dataset.abs_path
            db.session.delete(dataset)
            db.session.commit()
            path.unlink(missing_ok=True)
            flash("Dataset deleted.", "success")
        except SQLAlchemyError:
            db.session.rollback()
            flash("Could not delete the dataset.", "danger")
    return redirect(url_for("admin.datasets"))


# ------------------------------------------------------------------ models
@admin_bp.route("/models")
@admin_required
def models():
    rows = training_service.latest_run_rows()
    meta = predict.get_meta_or_none()
    runs, seen = [], set()
    for e in ModelEvaluation.query.order_by(ModelEvaluation.trained_at.desc(), ModelEvaluation.id.desc()).all():
        if e.run_id in seen:
            continue
        seen.add(e.run_id)
        group = [x for x in ModelEvaluation.query.filter_by(run_id=e.run_id).all()]
        best = max(group, key=lambda x: x.cv_f1_mean)
        runs.append({"run_id": e.run_id, "trained_at": e.trained_at, "dataset": e.dataset,
                     "active": next((x.model_name for x in group if x.is_active), "-"), "best_cv": best})
    charts = {
        "labels": [r.model_name for r in rows],
        "metrics": {name: [round(getattr(r, key) * 100, 1) for r in rows]
                    for name, key in [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"),
                                      ("F1 Score", "f1"), ("ROC-AUC", "roc_auc")]},
        "importance": {n: dict(sorted(m["feature_importance"].items(), key=lambda kv: -kv[1])[:10])
                       for n, m in (meta or {}).get("models", {}).items()},
    }
    from ml.features import FEATURE_SPECS
    charts["feature_labels"] = {k: v["label"] for k, v in FEATURE_SPECS.items()}
    return render_template("admin_models.html", rows=rows, meta=meta, runs=runs, charts=charts,
                           dataset=training_service.active_dataset())


@admin_bp.route("/models/retrain", methods=["POST"])
@admin_required
def retrain():
    dataset = training_service.active_dataset()
    if dataset is None:
        flash("No dataset is available. Upload one first.", "danger")
        return redirect(url_for("admin.datasets"))
    return _run_training(dataset)


@admin_bp.route("/models/activate", methods=["POST"])
@admin_required
def activate_model():
    name = request.form.get("model_name", "")
    available = [r.model_name for r in training_service.latest_run_rows()]
    if name not in available:
        flash("Unknown model. Pick one of the models from the latest training run.", "danger")
    else:
        try:
            training_service.activate_model(name)
            flash(f"'{name}' is now the model used for predictions.", "success")
        except Exception:  # noqa: BLE001
            db.session.rollback()
            current_app.logger.exception("Model switch failed")
            flash("Could not switch the model. Try retraining.", "danger")
    return redirect(url_for("admin.models"))
