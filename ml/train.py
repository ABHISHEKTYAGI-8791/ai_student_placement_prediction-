"""
Model training.

Usage from the command line (project root):
    python train_model.py                      # trains on data/placement_data.csv
    python train_model.py path/to/file.csv     # trains on another CSV

What happens:
    1. Load + validate + clean the CSV                (ml.preprocess)
    2. Stratified 80/20 train/test split
    3. Fit the preprocessor (median imputer + StandardScaler) on the TRAIN split only
    4. Train 4 models, run 5-fold cross-validation, evaluate on the untouched test split
    5. Choose the model with the best cross-validated F1 (see ml.evaluate.select_best_model)
    6. Save preprocessing.pkl, trained_model.pkl, all_models.pkl and metrics.json into /model
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from ml import paths
from ml.evaluate import cross_validate_model, evaluate_on_split, feature_importance, select_best_model
from ml.features import FEATURES, TARGET
from ml.preprocess import build_preprocessor, load_clean_dataset

TEST_SIZE = 0.20
CV_FOLDS = 5
RANDOM_STATE = 42


def model_factories():
    """The four candidate models. Hyper-parameters are modest to limit over-fitting."""
    return {
        "Logistic Regression": lambda: LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": lambda: DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, random_state=RANDOM_STATE),
        "Random Forest": lambda: RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=3,
                                                        random_state=RANDOM_STATE, n_jobs=1),
        "Gradient Boosting": lambda: GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3,
                                                                random_state=RANDOM_STATE),
    }


def train_all(df, cleaning_info, dataset_name, dataset_path, save=True):
    """Train + evaluate every model on a CLEAN DataFrame. Returns the metrics dict (also saved to disk)."""
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)     # fit on TRAIN only
    X_test_t = preprocessor.transform(X_test)

    fitted, results = {}, {}
    for name, factory in model_factories().items():
        model = factory()
        model.fit(X_train_t, y_train)
        entry = evaluate_on_split(model, X_train_t, y_train, X_test_t, y_test)
        entry.update(cross_validate_model(factory(), build_preprocessor(), X_train, y_train,
                                          folds=CV_FOLDS, seed=RANDOM_STATE))
        entry["feature_importance"] = feature_importance(model, FEATURES)
        fitted[name], results[name] = model, entry

    best, reason = select_best_model(results)
    placed = df[df[TARGET] == 1]
    metrics = {
        "run_id": datetime.now().strftime("%Y%m%d-%H%M%S"),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_name": dataset_name,
        "dataset_path": str(dataset_path),
        "sklearn_version": sklearn.__version__,
        "features": FEATURES,
        "active_model": best,
        "selection_reason": reason,
        "preprocessing": {
            **cleaning_info,
            "imputation": "Median (SimpleImputer) - fitted on the training split",
            "scaling": "StandardScaler (mean 0, std 1) - fitted on the training split",
            "categorical_encoding": "Not needed - all 15 features are numeric (OneHotEncoder is wired in for future categorical columns)",
            "test_size": TEST_SIZE, "cv_folds": CV_FOLDS, "random_state": RANDOM_STATE,
            "split": "Stratified train/test split (keeps the placed / not-placed ratio)",
            "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        },
        "models": results,
        # Reference statistics used by explanations / skill-gap targets
        "feature_means": {f: float(df[f].mean()) for f in FEATURES},
        "placed_means": {f: float(placed[f].mean()) for f in FEATURES},
        "placed_p75": {f: float(placed[f].quantile(0.75)) for f in FEATURES},
        "not_placed_means": {f: float(df[df[TARGET] == 0][f].mean()) for f in FEATURES},
    }

    if save:
        save_artifacts(preprocessor, fitted, best, metrics)
    return metrics


def save_artifacts(preprocessor, fitted, active_name, metrics):
    paths.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, paths.PREPROCESSOR_PATH)
    joblib.dump(fitted, paths.ALL_MODELS_PATH)
    joblib.dump({"name": active_name, "model": fitted[active_name], "features": FEATURES}, paths.MODEL_PATH)
    paths.METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def set_active_model(name):
    """Switch which trained model is used for predictions (no re-training needed)."""
    fitted = joblib.load(paths.ALL_MODELS_PATH)
    if name not in fitted:
        raise KeyError(f"Unknown model '{name}'.")
    metrics = json.loads(paths.METRICS_PATH.read_text(encoding="utf-8"))
    joblib.dump({"name": name, "model": fitted[name], "features": FEATURES}, paths.MODEL_PATH)
    metrics["active_model"] = name
    metrics["selection_reason"] = "Selected manually by an administrator."
    paths.METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def train_from_csv(csv_path, dataset_name=None, save=True):
    """Convenience wrapper: CSV path -> clean -> train."""
    csv_path = Path(csv_path)
    df, info = load_clean_dataset(csv_path)
    return train_all(df, info, dataset_name or csv_path.name, csv_path, save=save)


def print_summary(metrics):
    print(f"\nTrained on {metrics['preprocessing']['rows_after_cleaning']} rows "
          f"({metrics['preprocessing']['n_train']} train / {metrics['preprocessing']['n_test']} test)\n")
    header = f"{'Model':<22}{'Acc':>7}{'Prec':>7}{'Rec':>7}{'F1':>7}{'AUC':>7}{'CV-F1':>9}"
    print(header + "\n" + "-" * len(header))
    for name, r in metrics["models"].items():
        star = " <- active" if name == metrics["active_model"] else ""
        print(f"{name:<22}{r['accuracy']:>7.1%}{r['precision']:>7.1%}{r['recall']:>7.1%}{r['f1']:>7.1%}"
              f"{r['roc_auc']:>7.1%}{r['cv_f1_mean']:>9.1%}{star}")
    print("\n" + metrics["selection_reason"])
    print(f"Artifacts saved in: {paths.MODEL_DIR}")


if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else paths.DEFAULT_DATASET
    print(f"Training on {csv} ...")
    print_summary(train_from_csv(csv))
