"""
Feature schema for the placement model.

Every other module (validation, training, prediction, forms, simulator) reads the
feature list and the allowed ranges from HERE, so there is a single source of truth.
"""
import math
from collections import OrderedDict

TARGET = "placed"

# key -> metadata.   kind: "int" = whole number, "float" = decimal
FEATURE_SPECS = OrderedDict([
    # ---- Academic ----
    ("cgpa",             dict(label="CGPA",               min=0, max=10,  kind="float", step=0.01, group="Academic",   unit="/ 10")),
    ("tenth_percentage", dict(label="10th Percentage",    min=0, max=100, kind="float", step=0.1,  group="Academic",   unit="%")),
    ("twelfth_percentage", dict(label="12th Percentage",  min=0, max=100, kind="float", step=0.1,  group="Academic",   unit="%")),
    ("backlogs",         dict(label="Backlogs",           min=0, max=20,  kind="int",   step=1,    group="Academic",   unit="")),
    ("attendance",       dict(label="Attendance",         min=0, max=100, kind="float", step=0.1,  group="Academic",   unit="%")),
    # ---- Experience ----
    ("internships",      dict(label="Internships",        min=0, max=10,  kind="int",   step=1,    group="Experience", unit="")),
    ("projects",         dict(label="Projects",           min=0, max=30,  kind="int",   step=1,    group="Experience", unit="")),
    ("certifications",   dict(label="Certifications",     min=0, max=30,  kind="int",   step=1,    group="Experience", unit="")),
    ("hackathons",       dict(label="Hackathons",         min=0, max=30,  kind="int",   step=1,    group="Experience", unit="")),
    # ---- Skills (self / mentor rated 1-10) ----
    ("technical_skill",  dict(label="Technical Skill",    min=1, max=10,  kind="int",   step=1,    group="Skills",     unit="/ 10")),
    ("communication",    dict(label="Communication",      min=1, max=10,  kind="int",   step=1,    group="Skills",     unit="/ 10")),
    ("aptitude",         dict(label="Aptitude",           min=1, max=10,  kind="int",   step=1,    group="Skills",     unit="/ 10")),
    ("dsa_skill",        dict(label="DSA Skill",          min=1, max=10,  kind="int",   step=1,    group="Skills",     unit="/ 10")),
    ("problem_solving",  dict(label="Problem Solving",    min=1, max=10,  kind="int",   step=1,    group="Skills",     unit="/ 10")),
    ("interview_skill",  dict(label="Interview Skill",    min=1, max=10,  kind="int",   step=1,    group="Skills",     unit="/ 10")),
])

# Profile fields that are stored and shown but are NOT inputs of the ML model
EXTRA_PROFILE_SPECS = OrderedDict([
    ("programming_rating",     dict(label="Programming Rating",  min=1, max=10,  kind="int", step=1, group="Skills", unit="/ 10")),
    ("work_experience_months", dict(label="Work Experience (months)", min=0, max=240, kind="int", step=1, group="Experience", unit="")),
])

FEATURES = list(FEATURE_SPECS.keys())          # the 15 model inputs, in a fixed order
NUMERIC_FEATURES = FEATURES                    # all current features are numeric
CATEGORICAL_FEATURES = []                      # add names here if you extend the dataset (see README)


def label(key):
    return FEATURE_SPECS[key]["label"]


def format_value(key, value):
    """Human friendly value, e.g. 8.4, 3, 82.5%"""
    spec = FEATURE_SPECS[key]
    if value is None:
        return "-"
    if spec["kind"] == "int":
        text = str(int(round(float(value))))
    else:
        text = f"{float(value):.2f}".rstrip("0").rstrip(".")
    if spec["unit"] == "%":
        text += "%"
    return text


def parse_value(key, raw):
    """
    Validate ONE value. Returns (value, error_message).
    Rejects blanks, booleans, NaN/inf, text, out-of-range numbers and decimals for whole-number fields.
    """
    spec = FEATURE_SPECS.get(key) or EXTRA_PROFILE_SPECS[key]
    name = spec["label"]
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return None, f"{name} is required."
    if isinstance(raw, bool):
        return None, f"{name} must be a number."
    try:
        value = float(str(raw).strip()) if isinstance(raw, str) else float(raw)
    except (TypeError, ValueError):
        return None, f"{name} must be a number."
    if not math.isfinite(value):
        return None, f"{name} must be a valid number."
    if value < spec["min"] or value > spec["max"]:
        return None, f"{name} must be between {spec['min']} and {spec['max']}."
    if spec["kind"] == "int":
        if value != int(value):
            return None, f"{name} must be a whole number."
        value = int(value)
    else:
        value = round(value, 2)
    return value, None


def parse_features(data, keys=None):
    """
    Validate a dict / form of feature values.
    Returns (clean_values, errors) where errors maps field -> message.
    Unknown keys are ignored; missing keys are reported as errors.
    """
    keys = keys or FEATURES
    clean, errors = {}, {}
    for key in keys:
        value, err = parse_value(key, data.get(key))
        if err:
            errors[key] = err
        else:
            clean[key] = value
    return clean, errors
