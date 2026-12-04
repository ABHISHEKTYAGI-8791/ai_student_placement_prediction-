"""
Rule-based insights (NOT machine learning): recommendations, skill-gap analysis, career-role matching,
profile strength and profile completion.

Everything here works on a plain dict describing the student profile, so it is easy to unit-test.
"""
from ml.features import FEATURE_SPECS

# ------------------------------------------------------------------ skill gap
# key in profile dict, display name, key used to look up the target level in the training statistics
SKILLS = [
    ("programming_rating", "Programming", "technical_skill"),
    ("dsa_skill", "DSA", "dsa_skill"),
    ("technical_skill", "Technical Knowledge", "technical_skill"),
    ("communication", "Communication", "communication"),
    ("aptitude", "Aptitude", "aptitude"),
    ("problem_solving", "Problem Solving", "problem_solving"),
    ("interview_skill", "Interview Skills", "interview_skill"),
]
DEFAULT_TARGETS = {"technical_skill": 8, "dsa_skill": 8, "communication": 7, "aptitude": 7,
                   "problem_solving": 8, "interview_skill": 7}


def skill_targets(placed_p75=None):
    """
    Target level for each skill = the 75th percentile among PLACED students in the training dataset
    (a level that 3 out of 4 placed students reached), rounded to the nearest 0.5 and kept between
    6 and 9. Falls back to fixed defaults when no statistics are available.
    """
    targets = {}
    for _, _, stat_key in SKILLS:
        if placed_p75 and stat_key in placed_p75:
            targets[stat_key] = min(9.0, max(6.0, round(placed_p75[stat_key] * 2) / 2))
        else:
            targets[stat_key] = float(DEFAULT_TARGETS[stat_key])
    return targets


def skill_gap_analysis(profile, placed_p75=None):
    """Current vs target for the 7 skills + the 3 biggest gaps."""
    targets = skill_targets(placed_p75)
    rows = []
    for key, name, stat_key in SKILLS:
        current = profile.get(key)
        if current is None:
            continue
        target = targets[stat_key]
        gap = round(max(0.0, target - current), 1)
        rows.append({
            "key": key, "name": name, "current": float(current), "target": target, "gap": gap,
            "percent": round(min(100.0, current / target * 100), 0) if target else 100,
            "status": "On target" if gap == 0 else ("Close" if gap <= 1.5 else "Needs work"),
        })
    top3 = sorted([r for r in rows if r["gap"] > 0], key=lambda r: (-r["gap"], r["name"]))[:3]
    return {"skills": rows, "top_gaps": top3}


def skill_score(profile):
    """Average of the 7 skill ratings, shown as 0-100."""
    vals = [profile.get(k) for k, _, _ in SKILLS if profile.get(k) is not None]
    return round(sum(vals) / len(vals) * 10, 1) if vals else 0.0


# ------------------------------------------------------------------ profile strength / completion
def profile_strength(profile):
    """
    Simple weighted score (0-100), independent from the ML model:
        30% academics  (CGPA, 10th, 12th, attendance, minus a penalty for backlogs)
        40% skills     (average of the 7 skill ratings)
        30% experience (internships, projects, certifications, hackathons - capped at sensible levels)
    """
    def g(key, default=0):
        v = profile.get(key)
        return default if v is None else float(v)

    academic = (g("cgpa") / 10 + g("tenth_percentage") / 100 + g("twelfth_percentage") / 100 + g("attendance") / 100) / 4
    academic = max(0.0, academic - 0.05 * min(g("backlogs"), 4))
    skills = skill_score(profile) / 100
    experience = (min(g("internships"), 2) / 2 * 0.35 + min(g("projects"), 4) / 4 * 0.30 +
                  min(g("certifications"), 3) / 3 * 0.20 + min(g("hackathons"), 2) / 2 * 0.15)
    return round((0.30 * academic + 0.40 * skills + 0.30 * experience) * 100, 1)


def strength_label(score):
    if score >= 75:
        return "Strong"
    if score >= 55:
        return "Good"
    if score >= 35:
        return "Developing"
    return "Needs work"


# ------------------------------------------------------------------ recommendations
_PRIORITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def build_recommendations(p):
    """
    Dynamic, profile-based advice. Each item: priority, title, detail and (optionally) the
    feature + target value so the app can ask the ML model "what would this change be worth?".
    """
    recs = []

    def add(priority, title, detail, feature=None, target=None):
        recs.append({"priority": priority, "title": title, "detail": detail, "feature": feature, "target": target})

    cgpa = p["cgpa"]
    if cgpa < 6.5:
        add("High", "Focus on improving academic performance",
            f"Your CGPA is {cgpa:.2f}. Many recruiters shortlist at 6.5-7.0+, so prioritise core subjects and upcoming semester results.",
            "cgpa", min(10, round(cgpa + 0.5, 2)))
    elif cgpa < 7.5:
        add("Medium", "Push your CGPA higher",
            f"Your CGPA is {cgpa:.2f}. Raising it towards 7.5+ widens the number of companies you are eligible for.",
            "cgpa", min(10, round(cgpa + 0.4, 2)))
    if p["backlogs"] > 0:
        add("High", "Clear your backlogs",
            f"You have {p['backlogs']} backlog(s). Most companies require zero active backlogs - clear them at the earliest exam.",
            "backlogs", 0)
    if p["attendance"] < 75:
        add("Medium", "Improve attendance",
            f"Attendance is {p['attendance']:.0f}%. Many placement cells require at least 75%.", "attendance", 80)
    if p["projects"] < 3:
        add("High" if p["projects"] < 2 else "Medium", "Build 2-3 practical projects",
            "Build end-to-end projects (web app, ML model, database-backed tool), host them on GitHub and be ready to explain them.",
            "projects", max(3, p["projects"] + 1))
    if p["internships"] == 0:
        add("High", "Try to gain internship or real-world project experience",
            "Apply for internships, open-source contributions or freelance/real client projects - even one internship helps a lot.",
            "internships", 1)
    if p["certifications"] < 2:
        add("Medium", "Earn relevant certifications",
            "Complete 1-2 recognised certifications in your target area (cloud, data, programming, databases).",
            "certifications", max(2, p["certifications"] + 1))
    if p["hackathons"] == 0:
        add("Low", "Participate in a hackathon", "Hackathons build teamwork and rapid prototyping skills that interviewers value.",
            "hackathons", 1)

    skill_advice = [
        ("technical_skill", "Strengthen technical skills", "Practice programming and DSA, and revise core CS subjects (OS, DBMS, networks, OOP)."),
        ("dsa_skill", "Practice data structures & algorithms", "Solve 2-3 DSA problems daily (arrays, strings, trees, graphs, dynamic programming)."),
        ("problem_solving", "Sharpen problem solving", "Do timed coding contests and puzzles; explain your approach out loud before coding."),
        ("communication", "Improve communication", "Practice mock interviews and communication - group discussions, presentations and clear written English."),
        ("aptitude", "Improve aptitude", "Practice quantitative, logical reasoning and verbal aptitude tests regularly."),
        ("interview_skill", "Prepare for interviews", "Take mock HR and technical interviews, prepare your resume walk-through and project explanations."),
    ]
    for key, title, detail in skill_advice:
        value = p[key]
        if value < 6:
            add("High" if value <= 4 else "Medium", title, f"{FEATURE_SPECS[key]['label']} is {value}/10. {detail}", key, min(10, value + 2))
    if p["tenth_percentage"] < 60 or p["twelfth_percentage"] < 60:
        add("Low", "Offset lower school marks with strong skills",
            "Some companies filter on 10th/12th marks. Strong projects, internships and coding skills can balance this.")
    if not recs:
        add("Low", "Maintain your strong profile", "Keep practising interviews and coding, and start applying to companies that match your interests.")
    recs.sort(key=lambda r: _PRIORITY_ORDER[r["priority"]])
    return recs


# ------------------------------------------------------------------ career roles
CAREER_ROLES = [
    {"role": "Software Developer", "weights": {"programming_rating": 3, "dsa_skill": 3, "technical_skill": 3, "problem_solving": 2, "interview_skill": 1},
     "focus": "Data structures, system basics, one strong full-stack or backend project."},
    {"role": "Machine Learning / AI Engineer", "weights": {"technical_skill": 3, "programming_rating": 3, "problem_solving": 3, "aptitude": 2, "dsa_skill": 1},
     "focus": "Python, statistics, scikit-learn / deep-learning projects and a published notebook or app."},
    {"role": "Data Analyst", "weights": {"aptitude": 3, "problem_solving": 2, "communication": 2, "technical_skill": 2, "programming_rating": 1},
     "focus": "SQL, Excel/BI tools, data storytelling and small analysis case studies."},
    {"role": "QA / Test Engineer", "weights": {"technical_skill": 2, "problem_solving": 3, "aptitude": 2, "programming_rating": 2, "communication": 1},
     "focus": "Testing fundamentals, automation basics (Selenium / PyTest) and bug-report writing."},
    {"role": "Business / Systems Analyst", "weights": {"communication": 3, "aptitude": 3, "problem_solving": 2, "interview_skill": 2, "technical_skill": 1},
     "focus": "Requirement gathering, documentation, presentations and domain knowledge."},
    {"role": "IT Consultant / Support Engineer", "weights": {"communication": 3, "interview_skill": 2, "technical_skill": 2, "problem_solving": 2, "aptitude": 1},
     "focus": "Networks, OS and cloud fundamentals plus client-facing communication."},
]


def career_matches(profile, top_n=3):
    """Weighted average of the relevant skill ratings -> a 0-100 'fit' score per role (rule-based)."""
    out = []
    for role in CAREER_ROLES:
        total_w = sum(role["weights"].values())
        score = sum((profile.get(k) or 0) * w for k, w in role["weights"].items()) / (total_w * 10) * 100
        out.append({"role": role["role"], "match": round(score), "focus": role["focus"]})
    return sorted(out, key=lambda r: -r["match"])[:top_n]
