"""
Data validation, cleaning and the scikit-learn preprocessing pipeline.

Order of work for any dataset (uploaded or bundled):
    1. read_csv_safely()      -> raw DataFrame
    2. validate_dataframe()   -> report with errors / warnings (nothing is silently accepted)
    3. clean_dataframe()      -> numeric DataFrame, duplicates removed, labels mapped to 0/1
    4. build_preprocessor()   -> imputer (median) + StandardScaler, fitted ONLY on training data
"""
import io

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError, ParserError
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.features import CATEGORICAL_FEATURES, FEATURE_SPECS, FEATURES, NUMERIC_FEATURES, TARGET

MIN_ROWS = 50               # smallest dataset we accept for training
MIN_PER_CLASS = 10          # need enough of both classes for a stratified split + 5-fold CV
MAX_MISSING_FRACTION = 0.40  # a column that is >40% empty is rejected

TARGET_MAP = {
    "1": 1, "0": 0, "1.0": 1, "0.0": 0,
    "placed": 1, "not placed": 0, "not_placed": 0, "notplaced": 0, "unplaced": 0,
    "yes": 1, "no": 0, "y": 1, "n": 0, "true": 1, "false": 0,
}


class DatasetError(Exception):
    """Raised when a file cannot be read as a CSV dataset at all."""


# ---------------------------------------------------------------- reading
def read_csv_safely(source):
    """Read a CSV from a path or bytes. Raises DatasetError with a friendly message."""
    try:
        if isinstance(source, (bytes, bytearray)):
            raw = bytes(source)
        else:
            with open(source, "rb") as fh:
                raw = fh.read()
        if not raw.strip():
            raise DatasetError("The file is empty.")
        for encoding in ("utf-8-sig", "cp1252"):
            try:
                text = raw.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise DatasetError("The file encoding is not supported. Save it as a UTF-8 CSV.")
        return pd.read_csv(io.StringIO(text))
    except DatasetError:
        raise
    except EmptyDataError:
        raise DatasetError("The file is empty or has no header row.")
    except ParserError as exc:
        raise DatasetError(f"The file is not a valid CSV: {exc}")
    except OSError as exc:
        raise DatasetError(f"The file could not be opened: {exc}")


def normalize_columns(df):
    """Trim, lower-case and snake_case column names so 'CGPA ' == 'cgpa'."""
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_").replace("-", "_") for c in df.columns]
    return df


def _map_target(series):
    text = series.astype(str).str.strip().str.lower()
    mapped = text.map(TARGET_MAP)
    mapped[series.isna()] = np.nan
    return mapped


# ---------------------------------------------------------------- validation
def validate_dataframe(df_raw):
    """
    Check a raw DataFrame against the feature schema.
    Returns a dict: ok, errors[], warnings[], and simple statistics for the UI.
    """
    errors, warnings = [], []
    report = {
        "ok": False, "errors": errors, "warnings": warnings,
        "n_rows": int(len(df_raw)), "n_cols": int(df_raw.shape[1]),
        "columns": [str(c) for c in df_raw.columns],
        "missing_columns": [], "extra_columns": [],
        "missing_by_column": {}, "n_missing_cells": 0, "n_duplicates": 0,
        "class_counts": {},
    }
    if df_raw.empty:
        errors.append("The dataset has a header but no data rows.")
        return report

    df = normalize_columns(df_raw)
    if df.columns.duplicated().any():
        dups = sorted(set(df.columns[df.columns.duplicated()]))
        errors.append(f"Duplicate column names found: {', '.join(dups)}.")
        return report

    required = FEATURES + [TARGET]
    missing_cols = [c for c in required if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in required]
    report["missing_columns"], report["extra_columns"] = missing_cols, extra_cols
    if missing_cols:
        errors.append("Missing required column(s): " + ", ".join(missing_cols) +
                      ". Make sure the file is comma-separated and the header row matches the template.")
        return report
    if extra_cols:
        warnings.append("Extra column(s) will be ignored: " + ", ".join(extra_cols) + ".")

    # ---- numeric feature checks
    for col in FEATURES:
        spec = FEATURE_SPECS[col]
        series = df[col]
        numeric = pd.to_numeric(series, errors="coerce")
        bad_text = numeric.isna() & series.notna()
        if bad_text.any():
            examples = ", ".join(repr(v) for v in series[bad_text].astype(str).head(3))
            errors.append(f"Column '{col}' has {int(bad_text.sum())} non-numeric value(s), e.g. {examples}.")
            continue
        finite = numeric.replace([np.inf, -np.inf], np.nan)
        if finite.isna().sum() > numeric.isna().sum():
            errors.append(f"Column '{col}' contains infinite values.")
            continue
        out_of_range = (numeric < spec["min"]) | (numeric > spec["max"])
        if out_of_range.any():
            first_row = int(out_of_range.idxmax()) + 2  # +2 = header line + 1-based
            errors.append(f"Column '{col}' has {int(out_of_range.sum())} value(s) outside the allowed range "
                          f"{spec['min']}-{spec['max']} (first at CSV line {first_row}).")
        if spec["kind"] == "int":
            non_int = numeric.notna() & (numeric != numeric.round())
            if non_int.any():
                errors.append(f"Column '{col}' must contain whole numbers ({int(non_int.sum())} decimal value(s) found).")

    # ---- target checks
    target_mapped = _map_target(df[TARGET])
    unmapped = target_mapped.isna() & df[TARGET].notna()
    if unmapped.any():
        examples = ", ".join(repr(v) for v in df[TARGET][unmapped].astype(str).unique()[:4])
        errors.append(f"Column '{TARGET}' must contain 1/0 (or Placed/Not Placed, Yes/No). Unrecognised: {examples}.")
    n_missing_target = int(df[TARGET].isna().sum())
    if n_missing_target:
        warnings.append(f"{n_missing_target} row(s) have no '{TARGET}' label and will be dropped before training.")

    # ---- missing values and duplicates (reported, handled during cleaning)
    features_df = df[FEATURES]
    missing_by_col = {c: int(features_df[c].isna().sum()) for c in FEATURES if features_df[c].isna().any()}
    report["missing_by_column"] = missing_by_col
    report["n_missing_cells"] = int(sum(missing_by_col.values()))
    for col, n in missing_by_col.items():
        if n / len(df) > MAX_MISSING_FRACTION:
            errors.append(f"Column '{col}' is {n / len(df):.0%} empty - too much missing data to train reliably.")
    if missing_by_col:
        warnings.append(f"{report['n_missing_cells']} missing cell(s) in {len(missing_by_col)} column(s) "
                        f"will be filled with the column median during preprocessing.")
    report["n_duplicates"] = int(df[required].duplicated().sum())
    if report["n_duplicates"]:
        warnings.append(f"{report['n_duplicates']} duplicate row(s) will be removed before training.")

    # ---- size / class balance (only meaningful if labels are valid)
    if not unmapped.any():
        deduped = df[required].drop_duplicates()
        labels = _map_target(deduped[TARGET]).dropna()
        counts = labels.value_counts()
        report["class_counts"] = {"placed": int(counts.get(1, 0)), "not_placed": int(counts.get(0, 0))}
        if len(labels) < MIN_ROWS:
            errors.append(f"Only {len(labels)} usable rows after cleaning - at least {MIN_ROWS} are required.")
        elif min(counts.get(1, 0), counts.get(0, 0)) < MIN_PER_CLASS:
            errors.append(f"Each class needs at least {MIN_PER_CLASS} rows (placed={int(counts.get(1, 0))}, "
                          f"not placed={int(counts.get(0, 0))}).")
    report["ok"] = not errors
    return report


# ---------------------------------------------------------------- cleaning
def clean_dataframe(df_raw):
    """
    Turn a VALID raw DataFrame into a clean training frame (features + 'placed').
    Returns (clean_df, info) where info documents what was changed.
    """
    df = normalize_columns(df_raw)[FEATURES + [TARGET]].copy()
    info = {"rows_loaded": int(len(df))}
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[TARGET] = _map_target(df[TARGET])

    info["missing_cells_before"] = int(df[FEATURES].isna().sum().sum())
    info["missing_by_column"] = {c: int(df[c].isna().sum()) for c in FEATURES if df[c].isna().any()}

    before = len(df)
    df = df.dropna(subset=[TARGET])
    info["rows_dropped_missing_label"] = int(before - len(df))

    before = len(df)
    df = df.drop_duplicates()
    info["duplicates_removed"] = int(before - len(df))

    df[TARGET] = df[TARGET].astype(int)
    df = df.reset_index(drop=True)
    info["rows_after_cleaning"] = int(len(df))
    info["class_counts"] = {"placed": int((df[TARGET] == 1).sum()), "not_placed": int((df[TARGET] == 0).sum())}
    return df, info


def load_clean_dataset(path):
    """Read + validate + clean in one call. Raises DatasetError if the file is unusable."""
    raw = read_csv_safely(path)
    report = validate_dataframe(raw)
    if not report["ok"]:
        raise DatasetError("Dataset is invalid: " + " ".join(report["errors"]))
    return clean_dataframe(raw)


# ---------------------------------------------------------------- statistics for the UI
def basic_statistics(df_raw):
    """describe()-style table (count, mean, std, min, quartiles, max) for the numeric columns."""
    df = normalize_columns(df_raw)
    rows = []
    for col in df.columns:
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.notna().sum() == 0:
            continue
        rows.append({
            "column": col, "count": int(numeric.count()),
            "mean": round(float(numeric.mean()), 2), "std": round(float(numeric.std() if numeric.count() > 1 else 0), 2),
            "min": round(float(numeric.min()), 2), "q25": round(float(numeric.quantile(.25)), 2),
            "median": round(float(numeric.median()), 2), "q75": round(float(numeric.quantile(.75)), 2),
            "max": round(float(numeric.max()), 2),
        })
    return rows


def preview_rows(df_raw, n=10):
    df = df_raw.head(n).copy()
    df = df.astype(object).where(df.notna(), "")
    return [str(c) for c in df.columns], df.values.tolist()


# ---------------------------------------------------------------- the sklearn preprocessor
def build_preprocessor():
    """
    ColumnTransformer that:
      * fills missing numeric values with the MEDIAN            (SimpleImputer)
      * scales numeric columns to mean 0 / std 1                (StandardScaler)
      * one-hot encodes categorical columns IF any are configured (CATEGORICAL_FEATURES)
    It is fitted on the training split only, so no information leaks from the test set.
    """
    transformers = [("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                      ("scaler", StandardScaler())]), list(NUMERIC_FEATURES))]
    if CATEGORICAL_FEATURES:
        transformers.append(("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                              ("onehot", OneHotEncoder(handle_unknown="ignore"))]),
                             list(CATEGORICAL_FEATURES)))
    return ColumnTransformer(transformers, sparse_threshold=0)
