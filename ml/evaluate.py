"""Model evaluation helpers: test-set metrics, cross-validation, feature importance, model selection."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.base import clone


def evaluate_on_split(model, X_train_t, y_train, X_test_t, y_test):
    """Accuracy / precision / recall / F1 / ROC-AUC on the held-out test set + confusion matrix."""
    pred = model.predict(X_test_t)
    proba = model.predict_proba(X_test_t)[:, list(model.classes_).index(1)]
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "train_accuracy": float(accuracy_score(y_train, model.predict(X_train_t))),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def cross_validate_model(estimator, preprocessor, X_train, y_train, folds=5, seed=42):
    """
    5-fold stratified cross-validation on the TRAINING split only.
    The preprocessor is inside the pipeline, so it is re-fitted inside every fold (no leakage).
    """
    pipe = Pipeline([("prep", clone(preprocessor)), ("clf", clone(estimator))])
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = cross_validate(pipe, X_train, y_train, cv=cv, n_jobs=1,
                            scoring=["accuracy", "precision", "recall", "f1", "roc_auc"])
    out = {}
    for name in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        vals = scores[f"test_{name}"]
        out[f"cv_{name}_mean"] = float(np.mean(vals))
        out[f"cv_{name}_std"] = float(np.std(vals))
    return out


def feature_importance(model, feature_names):
    """
    Normalised importance (sums to 1) so different model types can be compared:
      * Logistic Regression -> absolute value of the coefficients (features are standardised)
      * Trees / Forest / Boosting -> built-in feature_importances_
    """
    if hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        raw = np.abs(np.asarray(model.coef_, dtype=float)).ravel()
    else:
        return {}
    total = raw.sum() or 1.0
    return {name: float(v / total) for name, v in zip(feature_names, raw)}


def select_best_model(results):
    """
    Pick the model to deploy by cross-validated F1 (NOT test accuracy alone).
    Models within 0.005 of the best F1 are considered tied and the one with the smaller
    train-vs-test accuracy gap (less over-fitting) wins.
    Returns (name, human readable reason).
    """
    best_f1 = max(r["cv_f1_mean"] for r in results.values())
    tied = [n for n, r in results.items() if best_f1 - r["cv_f1_mean"] <= 0.005]
    winner = min(tied, key=lambda n: abs(results[n]["train_accuracy"] - results[n]["accuracy"]))
    r = results[winner]
    gap = r["train_accuracy"] - r["accuracy"]
    reason = (f"{winner} has the best cross-validated F1 ({r['cv_f1_mean']:.1%}) among the candidates"
              f"{' (tie broken by the smallest train/test gap)' if len(tied) > 1 else ''}; "
              f"test F1 {r['f1']:.1%}, ROC-AUC {r['roc_auc']:.1%}, train-test accuracy gap {gap:+.1%}.")
    return winner, reason
