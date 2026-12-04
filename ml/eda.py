"""Exploratory data analysis: turns a CLEAN dataset into chart-ready numbers (all computed with pandas)."""
import numpy as np

from ml.features import FEATURE_SPECS, FEATURES, TARGET

SKILL_COLUMNS = ["technical_skill", "dsa_skill", "problem_solving", "communication", "aptitude", "interview_skill"]
_cache = {}


def _rate_by_count(df, column, cap):
    """Placement rate for count-type columns (0, 1, 2 ... cap+)."""
    values = df[column].clip(upper=cap)
    labels, rates, counts = [], [], []
    for v in range(0, cap + 1):
        subset = df[values == v]
        labels.append(f"{v}+" if v == cap else str(v))
        counts.append(int(len(subset)))
        rates.append(round(float(subset[TARGET].mean() * 100), 1) if len(subset) >= 5 else None)
    return {"labels": labels, "rates": rates, "counts": counts}


def compute_eda(df):
    placed, not_placed = df[df[TARGET] == 1], df[df[TARGET] == 0]

    # CGPA histogram (0.5 wide bins) split by outcome + placement rate per bin
    edges = np.arange(4.0, 10.5, 0.5)
    labels, hist_placed, hist_not, rate = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (df["cgpa"] >= lo) & ((df["cgpa"] < hi) if hi < 10 else (df["cgpa"] <= hi))
        sub = df[mask]
        labels.append(f"{lo:.1f}-{hi:.1f}")
        hist_placed.append(int((sub[TARGET] == 1).sum()))
        hist_not.append(int((sub[TARGET] == 0).sum()))
        rate.append(round(float(sub[TARGET].mean() * 100), 1) if len(sub) >= 5 else None)

    skills = {}
    for col in SKILL_COLUMNS:
        counts = [int((df[col] == v).sum()) for v in range(1, 11)]
        skills[col] = {"label": FEATURE_SPECS[col]["label"], "counts": counts}

    corr_cols = FEATURES + [TARGET]
    corr = df[corr_cols].corr().fillna(0).round(2)
    with_target = corr[TARGET].drop(TARGET).sort_values(ascending=False)

    return {
        "summary": {
            "rows": int(len(df)), "placed": int(len(placed)), "not_placed": int(len(not_placed)),
            "placed_rate": round(float(df[TARGET].mean() * 100), 1),
            "avg_cgpa": round(float(df["cgpa"].mean()), 2),
            "avg_cgpa_placed": round(float(placed["cgpa"].mean()), 2),
            "avg_cgpa_not_placed": round(float(not_placed["cgpa"].mean()), 2),
        },
        "distribution": {"labels": ["Placed", "Not placed"], "values": [int(len(placed)), int(len(not_placed))]},
        "cgpa": {"labels": labels, "placed": hist_placed, "not_placed": hist_not, "rate": rate},
        "internships": _rate_by_count(df, "internships", 3),
        "projects": _rate_by_count(df, "projects", 5),
        "certifications": _rate_by_count(df, "certifications", 4),
        "skills": skills,
        "skill_avg": {
            "labels": [FEATURE_SPECS[c]["label"] for c in SKILL_COLUMNS],
            "placed": [round(float(placed[c].mean()), 2) for c in SKILL_COLUMNS],
            "not_placed": [round(float(not_placed[c].mean()), 2) for c in SKILL_COLUMNS],
        },
        "correlation": {
            "labels": [FEATURE_SPECS[c]["label"] if c in FEATURE_SPECS else "Placed" for c in corr_cols],
            "matrix": corr.values.tolist(),
        },
        "target_corr": {"labels": [FEATURE_SPECS[c]["label"] for c in with_target.index],
                        "values": [float(v) for v in with_target.values]},
    }


def compute_eda_cached(path, loader):
    """Recompute only when the CSV file changed. `loader(path)` must return (clean_df, info)."""
    stamp = path.stat().st_mtime_ns
    key = str(path)
    if key not in _cache or _cache[key][0] != stamp:
        df, _ = loader(path)
        _cache[key] = (stamp, compute_eda(df))
    return _cache[key][1]
