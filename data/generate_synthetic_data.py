"""
Generates the SYNTHETIC demo dataset  ->  data/placement_data.csv

The rows are NOT real students. They are produced from a made-up statistical
process (a hidden "ability" and "effort" level drive marks, skills and experience,
and a noisy logistic formula decides "placed"). It exists only so the project can be
demonstrated without collecting personal data.

Run:   python data/generate_synthetic_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "placement_data.csv"
N_ROWS = 1500
SEED = 42

COLUMNS = ["cgpa", "tenth_percentage", "twelfth_percentage", "backlogs", "attendance",
           "internships", "projects", "certifications", "hackathons",
           "technical_skill", "communication", "aptitude", "dsa_skill",
           "problem_solving", "interview_skill", "placed"]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def generate(n=N_ROWS, seed=SEED):
    rng = np.random.default_rng(seed)
    ability = rng.normal(0, 1, n)     # hidden academic / technical ability
    effort = rng.normal(0, 1, n)      # hidden effort / engagement

    def rating(base, a, e, noise):
        return np.clip(np.round(base + a * ability + e * effort + rng.normal(0, noise, n)), 1, 10).astype(int)

    cgpa = np.clip(7.2 + 0.9 * ability + 0.3 * effort + rng.normal(0, 0.45, n), 4.5, 9.9).round(2)
    tenth = np.clip(72 + 8 * ability + rng.normal(0, 7, n), 45, 99).round(1)
    twelfth = np.clip(70 + 6 * ability + rng.normal(0, 8, n), 45, 99).round(1)
    backlogs = np.minimum(rng.poisson(np.exp(-1.0 - 0.9 * ability)), 6)
    attendance = np.clip(80 + 6 * effort + 3 * ability + rng.normal(0, 6, n), 50, 100).round(1)

    internships = np.clip(rng.poisson(np.exp(-0.5 + 0.35 * effort + 0.15 * ability)), 0, 4)
    projects = np.clip(rng.poisson(np.exp(0.6 + 0.3 * effort + 0.15 * ability)), 0, 10)
    certifications = np.clip(rng.poisson(np.exp(0.4 + 0.3 * effort)), 0, 8)
    hackathons = np.clip(rng.poisson(np.exp(-0.4 + 0.35 * effort + 0.1 * ability)), 0, 6)

    technical = rating(5.6, 1.2, 0.8, 1.0)
    communication = rating(6.0, 0.4, 0.6, 1.5)
    aptitude = rating(5.8, 1.1, 0.3, 1.3)
    dsa = rating(5.0, 1.3, 0.7, 1.2)
    problem = np.clip(np.round(5.5 + 0.9 * ability + 0.5 * effort + 0.15 * (dsa - 5) + rng.normal(0, 1.0, n)), 1, 10).astype(int)
    interview = np.clip(np.round(5.5 + 0.3 * ability + 0.5 * effort + 0.5 * (communication - 6) + rng.normal(0, 1.2, n)), 1, 10).astype(int)

    # Noisy logistic formula for the "true" placement chance (also a small non-linear penalty for very low CGPA)
    z = (0.9 * (cgpa - 7) + 0.02 * (tenth - 70) + 0.015 * (twelfth - 70) - 0.6 * backlogs
         + 0.03 * (attendance - 80) + 0.55 * internships + 0.25 * projects + 0.15 * certifications
         + 0.20 * hackathons + 0.28 * (technical - 5.5) + 0.22 * (communication - 6)
         + 0.15 * (aptitude - 5.8) + 0.25 * (dsa - 5) + 0.15 * (problem - 5.5)
         + 0.22 * (interview - 5.5) - 1.5 * (cgpa < 6.0) + rng.normal(0, 0.8, n))

    # choose the intercept so that about 58% of students are placed
    lo, hi = -15.0, 15.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if sigmoid(z + mid).mean() > 0.58:
            hi = mid
        else:
            lo = mid
    placed = (rng.random(n) < sigmoid(z + (lo + hi) / 2)).astype(int)

    df = pd.DataFrame({
        "cgpa": cgpa, "tenth_percentage": tenth, "twelfth_percentage": twelfth,
        "backlogs": backlogs, "attendance": attendance, "internships": internships,
        "projects": projects, "certifications": certifications, "hackathons": hackathons,
        "technical_skill": technical, "communication": communication, "aptitude": aptitude,
        "dsa_skill": dsa, "problem_solving": problem, "interview_skill": interview,
        "placed": placed,
    })[COLUMNS]
    return df


if __name__ == "__main__":
    data = generate()
    data.to_csv(OUT, index=False)
    print(f"Wrote {len(data)} synthetic rows to {OUT}  (placed rate: {data['placed'].mean():.1%})")
