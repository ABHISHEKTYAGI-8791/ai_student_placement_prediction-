"""Public landing page, EDA page and health check."""
from flask import Blueprint, jsonify, redirect, render_template, url_for

from extensions import db
from ml import predict
from ml.eda import compute_eda_cached
from ml.preprocess import DatasetError, load_clean_dataset
from services import training_service
from utils.auth import current_user, login_required

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def index():
    user = current_user()
    if user is not None:
        return redirect(url_for("admin.dashboard" if user.is_admin else "student.dashboard"))
    return render_template("index.html")


@main_bp.route("/eda")
@login_required
def eda():
    """Exploratory data analysis of the dataset the current models were trained on."""
    dataset = training_service.active_dataset()
    data, error = None, None
    if dataset is None:
        error = "No dataset is registered yet."
    else:
        try:
            data = compute_eda_cached(dataset.abs_path, load_clean_dataset)
        except (DatasetError, OSError) as exc:
            error = f"The dataset could not be analysed: {exc}"
    return render_template("eda.html", dataset=dataset, eda=data, error=error)


@main_bp.route("/api/health")
def health():
    """Simple status endpoint (useful to check the server and model are alive)."""
    try:
        db.session.execute(db.text("SELECT 1"))
        database = "ok"
    except Exception:  # noqa: BLE001
        database = "error"
    return jsonify({"status": "ok", "database": database, "model_ready": predict.is_ready()})
