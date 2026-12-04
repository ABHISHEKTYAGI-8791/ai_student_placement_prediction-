"""
Prediction engine.

Loads the saved preprocessor + active model and turns a dict of the 15 features into:
    probability, status, risk level, and an explanation of the most influential factors.

Explanations use a simple, model-agnostic technique (easy to explain in a viva):
    "What would the probability be if THIS feature were replaced by the average student's value?"
    impact = probability(student) - probability(student with that one feature set to the dataset mean)
    A positive impact means the feature is pushing the estimate UP, a negative one pulls it DOWN.
"""
import json
import threading

import joblib
import pandas as pd
import sklearn

from ml import paths
from ml.features import FEATURES, FEATURE_SPECS, format_value, label

LOW_RISK_THRESHOLD = 70.0      # probability >= 70%  -> Low risk
MEDIUM_RISK_THRESHOLD = 40.0   # 40% - 70%           -> Medium risk, below 40% -> High risk
DECISION_THRESHOLD = 0.50      # probability >= 50%  -> "LIKELY PLACED"

_lock = threading.Lock()
_state = {"key": None, "pre": None, "bundle": None, "meta": None}


class ModelNotAvailableError(RuntimeError):
    """Raised when the model files are missing or cannot be loaded."""


# ------------------------------------------------------------------ loading
def _artifact_key():
    try:
        return tuple(p.stat().st_mtime_ns for p in (paths.PREPROCESSOR_PATH, paths.MODEL_PATH, paths.METRICS_PATH))
    except FileNotFoundError:
        return None


def _load():
    with _lock:
        key = _artifact_key()
        if key is None:
            raise ModelNotAvailableError("No trained model found. An administrator needs to train the model first.")
        if _state["key"] != key:
            try:
                pre = joblib.load(paths.PREPROCESSOR_PATH)
                bundle = joblib.load(paths.MODEL_PATH)
                meta = json.loads(paths.METRICS_PATH.read_text(encoding="utf-8"))
            except Exception as exc:  # corrupted / incompatible pickle
                raise ModelNotAvailableError(f"The trained model could not be loaded ({exc}). Please retrain it.") from exc
            _state.update(key=key, pre=pre, bundle=bundle, meta=meta)
        return _state


def is_ready():
    try:
        _load()
        return True
    except ModelNotAvailableError:
        return False


def artifacts_are_current():
    """True if the saved model can be loaded with the installed scikit-learn and the current feature list."""
    try:
        state = _load()
    except ModelNotAvailableError:
        return False
    meta = state["meta"]
    return meta.get("sklearn_version") == sklearn.__version__ and meta.get("features") == FEATURES


def get_meta():
    return _load()["meta"]


def get_meta_or_none():
    try:
        return _load()["meta"]
    except ModelNotAvailableError:
        return None


def active_model_name():
    return _load()["bundle"]["name"]


# ------------------------------------------------------------------ core prediction
def predict_proba_rows(rows):
    """List of feature dicts -> list of placement probabilities (0..1). One batch call = fast."""
    state = _load()
    frame = pd.DataFrame(rows, columns=FEATURES).astype(float)
    model = state["bundle"]["model"]
    proba = model.predict_proba(state["pre"].transform(frame))
    placed_col = list(model.classes_).index(1)
    return [float(p) for p in proba[:, placed_col]]


def risk_level(probability_pct):
    if probability_pct >= LOW_RISK_THRESHOLD:
        return "Low"
    if probability_pct >= MEDIUM_RISK_THRESHOLD:
        return "Medium"
    return "High"


def status_label(probability_pct):
    return "LIKELY PLACED" if probability_pct >= DECISION_THRESHOLD * 100 else "LIKELY NOT PLACED"


def _summarise(probability):
    pct = round(probability * 100, 1)
    return {
        "probability": pct,
        "predicted_placed": pct >= DECISION_THRESHOLD * 100,
        "status": status_label(pct),
        "risk_level": risk_level(pct),
    }


def predict_one(features):
    result = _summarise(predict_proba_rows([features])[0])
    result["model_name"] = active_model_name()
    return result


# ------------------------------------------------------------------ explanation
_POSITIVE = {
    "cgpa": "Strong CGPA", "tenth_percentage": "Good 10th-grade score", "twelfth_percentage": "Good 12th-grade score",
    "backlogs": "Few or no backlogs", "attendance": "Good attendance", "internships": "Internship experience",
    "projects": "Good project count", "certifications": "Relevant certifications", "hackathons": "Hackathon participation",
    "technical_skill": "Good technical skills", "communication": "Good communication", "aptitude": "Strong aptitude",
    "dsa_skill": "Good DSA skills", "problem_solving": "Good problem solving", "interview_skill": "Good interview skills",
}
_NEGATIVE = {
    "cgpa": "CGPA below the dataset average", "tenth_percentage": "10th-grade score below average",
    "twelfth_percentage": "12th-grade score below average", "backlogs": "Backlogs are pulling the estimate down",
    "attendance": "Low attendance", "internships": "Little or no internship experience", "projects": "Low project count",
    "certifications": "Few certifications", "hackathons": "No/low hackathon participation",
    "technical_skill": "Technical skills need work", "communication": "Communication needs work",
    "aptitude": "Aptitude needs work", "dsa_skill": "DSA skills need work", "problem_solving": "Problem solving needs work",
    "interview_skill": "Interview skills need work",
}


def explain(features, probability, top_n=4, min_impact=0.5):
    """Return {'strengths': [...], 'weaknesses': [...]} with per-feature impact in percentage points."""
    means = get_meta()["feature_means"]
    variants = []
    for key in FEATURES:
        row = dict(features)
        row[key] = means[key]
        variants.append(row)
    base_pct = probability * 100
    factors = []
    for key, p_without in zip(FEATURES, predict_proba_rows(variants)):
        impact = round(base_pct - p_without * 100, 1)
        if abs(impact) < min_impact:
            continue
        value = features[key]
        positive = impact > 0
        phrase = (_POSITIVE if positive else _NEGATIVE)[key]
        if key == "backlogs" and positive and value == 0:
            phrase = "No backlogs"
        factors.append({
            "feature": key, "label": label(key), "value": format_value(key, value),
            "text": f"{phrase} ({format_value(key, value)})", "impact": impact,
            "average": f"{means[key]:.1f}",
        })
    strengths = sorted([f for f in factors if f["impact"] > 0], key=lambda f: -f["impact"])[:top_n]
    weaknesses = sorted([f for f in factors if f["impact"] < 0], key=lambda f: f["impact"])[:top_n]
    return {"strengths": strengths, "weaknesses": weaknesses}


def predict_with_explanation(features):
    """Full prediction used by the 'Run Prediction' page."""
    probability = predict_proba_rows([features])[0]
    result = _summarise(probability)
    result["model_name"] = active_model_name()
    result["factors"] = explain(features, probability)
    return result


# ------------------------------------------------------------------ what-if support
def probability_gains(features, targets):
    """
    For each {feature: new_value} in `targets`, how many percentage points would the estimate change
    if ONLY that feature were changed? Returns {feature: points}.
    """
    keys = list(targets)
    rows = [dict(features)] + [{**features, k: targets[k]} for k in keys]
    probs = predict_proba_rows(rows)
    base = round(probs[0] * 100, 1)
    return {k: round(round(p * 100, 1) - base, 1) for k, p in zip(keys, probs[1:])}


def simulate(features, changes):
    """Compare the current profile with a modified copy. `changes` must already be validated."""
    changed = {k: v for k, v in changes.items() if k in FEATURE_SPECS and float(v) != float(features[k])}
    modified = {**features, **changed}
    rows = [features, modified] + [{**features, k: v} for k, v in changed.items()]
    probs = predict_proba_rows(rows)
    current, simulated = _summarise(probs[0]), _summarise(probs[1])
    per_change = []
    for (k, v), p in zip(changed.items(), probs[2:]):
        per_change.append({
            "feature": k, "label": label(k), "from": format_value(k, features[k]), "to": format_value(k, v),
            "impact": round(round(p * 100, 1) - current["probability"], 1),
        })
    return {
        "current": current, "simulated": simulated,
        "difference": round(simulated["probability"] - current["probability"], 1),
        "changes": per_change, "model_name": active_model_name(),
    }
