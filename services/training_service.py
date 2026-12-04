"""Glue between the ML code (ml/) and the database: train, record evaluations, switch models."""
import json
import logging
from datetime import datetime

from extensions import db
from database.models import Dataset, ModelEvaluation
from ml import paths, predict
from ml.preprocess import load_clean_dataset, read_csv_safely, validate_dataframe
from ml.train import set_active_model, train_all

log = logging.getLogger(__name__)
METRIC_FIELDS = ["accuracy", "precision", "recall", "f1", "roc_auc", "train_accuracy", "cv_accuracy_mean",
                 "cv_accuracy_std", "cv_precision_mean", "cv_recall_mean", "cv_f1_mean", "cv_f1_std", "cv_roc_auc_mean"]


# ------------------------------------------------------------------ datasets
def ensure_default_dataset():
    """Register the bundled synthetic CSV in the database (once)."""
    dataset = Dataset.query.filter_by(is_default=True).first()
    if dataset is not None:
        return dataset
    csv_path = paths.DEFAULT_DATASET
    if not csv_path.exists():
        return None
    raw = read_csv_safely(csv_path)
    report = validate_dataframe(raw)
    dataset = Dataset(
        name="Synthetic demo dataset", original_filename=csv_path.name,
        stored_path=csv_path.relative_to(paths.BASE_DIR).as_posix(),
        n_rows=report["n_rows"], n_cols=report["n_cols"], n_missing=report["n_missing_cells"],
        n_duplicates=report["n_duplicates"], is_default=True, is_synthetic=True, status="validated",
    )
    db.session.add(dataset)
    db.session.commit()
    return dataset


def active_dataset():
    return Dataset.query.filter_by(is_active=True).first() or Dataset.query.filter_by(is_default=True).first()


# ------------------------------------------------------------------ recording results
def record_evaluations(metrics, dataset):
    """Store one ModelEvaluation row per model for this training run and mark the active one."""
    for old in ModelEvaluation.query.filter_by(is_active=True).all():
        old.is_active = False
    trained_at = datetime.fromisoformat(metrics["trained_at"])
    for name, r in metrics["models"].items():
        (tn, fp), (fn, tp) = r["confusion_matrix"]
        row = ModelEvaluation(
            run_id=metrics["run_id"], dataset_id=dataset.id if dataset else None, model_name=name,
            trained_at=trained_at, is_active=(name == metrics["active_model"]),
            tn=tn, fp=fp, fn=fn, tp=tp,
            n_train=metrics["preprocessing"]["n_train"], n_test=metrics["preprocessing"]["n_test"],
            **{f: r[f] for f in METRIC_FIELDS},
        )
        db.session.add(row)
    db.session.commit()


def train_on_dataset(dataset):
    """Train all models on a Dataset row, save artifacts, update the database. Returns metrics."""
    df, info = load_clean_dataset(dataset.abs_path)          # raises DatasetError if invalid
    metrics = train_all(df, info, dataset.name, dataset.abs_path)
    for d in Dataset.query.filter_by(is_active=True).all():
        d.is_active = False
    dataset.is_active = True
    dataset.status = "trained"
    db.session.commit()
    record_evaluations(metrics, dataset)
    return metrics


def activate_model(name):
    """Make `name` the model used for predictions (files + database)."""
    set_active_model(name)
    meta = predict.get_meta()  # reloads because the files changed
    rows = ModelEvaluation.query.filter_by(run_id=meta["run_id"]).all()
    for row in rows:
        row.is_active = (row.model_name == name)
    db.session.commit()


def latest_run_id():
    row = ModelEvaluation.query.order_by(ModelEvaluation.trained_at.desc(), ModelEvaluation.id.desc()).first()
    return row.run_id if row else None


def latest_run_rows():
    run_id = latest_run_id()
    if not run_id:
        return []
    return ModelEvaluation.query.filter_by(run_id=run_id).order_by(ModelEvaluation.id).all()


# ------------------------------------------------------------------ start-up checks
def ensure_model_ready():
    """
    Called at start-up:
      * If the saved model is missing, unreadable or built with a different scikit-learn version -> retrain.
      * If the model is fine but the database has no evaluation rows for it -> copy them from metrics.json.
    Never raises: the app should still start (admin pages explain what to do).
    """
    try:
        dataset = ensure_default_dataset()
        if not predict.artifacts_are_current():
            target = active_dataset() or dataset
            if target is None:
                log.warning("No dataset available to train the initial model.")
                return False
            print("[setup] Training models (first run or scikit-learn version changed) ...")
            train_on_dataset(target)
            print("[setup] Model training finished.")
            return True
        meta = json.loads(paths.METRICS_PATH.read_text(encoding="utf-8"))
        if ModelEvaluation.query.filter_by(run_id=meta["run_id"]).count() == 0:
            match = Dataset.query.filter_by(is_default=True).first() if "placement_data" in meta.get("dataset_path", "") else None
            if match is not None:
                for d in Dataset.query.filter_by(is_active=True).all():
                    d.is_active = False
                match.is_active, match.status = True, "trained"
                db.session.commit()
            record_evaluations(meta, match)
        return True
    except Exception as exc:  # noqa: BLE001 - startup must not crash the whole app
        db.session.rollback()
        log.exception("Model bootstrap failed: %s", exc)
        print(f"[setup] WARNING: model could not be prepared automatically: {exc}")
        return False
