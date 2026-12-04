"""Server-side validation for the registration and profile forms (never trust the browser)."""
import re
from datetime import date

from ml.features import FEATURES, parse_value

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
PHONE_RE = re.compile(r"^\+?[0-9][0-9 \-]{6,17}$")

# every numeric profile field, in form order
NUMERIC_PROFILE_FIELDS = ["cgpa", "tenth_percentage", "twelfth_percentage", "backlogs", "attendance",
                          "programming_rating", "technical_skill", "communication", "aptitude", "dsa_skill",
                          "problem_solving", "interview_skill", "internships", "projects", "certifications",
                          "hackathons", "work_experience_months"]


def graduation_years():
    year = date.today().year
    return list(range(year - 1, year + 7))


def validate_password(password):
    if len(password) < 8:
        return "Password must be at least 8 characters long."
    if not re.search(r"[A-Za-z]", password) or not re.search(r"[0-9]", password):
        return "Password must contain at least one letter and one number."
    if len(password) > 128:
        return "Password is too long."
    return None


def validate_name(name):
    if len(name) < 2 or len(name) > 80:
        return "Name must be between 2 and 80 characters."
    return None


def validate_registration(form, departments):
    """Returns (clean_values, errors)."""
    values = {
        "name": " ".join(form.get("name", "").split()),
        "email": form.get("email", "").strip().lower(),
        "department": form.get("department", "").strip(),
        "graduation_year": form.get("graduation_year", "").strip(),
    }
    password, confirm = form.get("password", ""), form.get("confirm_password", "")
    errors = {}
    if (err := validate_name(values["name"])):
        errors["name"] = err
    if not EMAIL_RE.match(values["email"]) or len(values["email"]) > 120:
        errors["email"] = "Enter a valid email address."
    if (err := validate_password(password)):
        errors["password"] = err
    elif password != confirm:
        errors["confirm_password"] = "Passwords do not match."
    if values["department"] and values["department"] not in departments:
        errors["department"] = "Choose a department from the list."
    if values["graduation_year"]:
        if not values["graduation_year"].isdigit() or int(values["graduation_year"]) not in graduation_years():
            errors["graduation_year"] = "Choose a valid graduation year."
    return values, errors


def validate_profile(form, departments, genders):
    """
    Validate the profile form. Blank optional/numeric fields are allowed (they lower the completion %),
    but anything typed must be valid. Returns (values, errors).
    """
    values, errors = {}, {}

    name = " ".join(form.get("name", "").split())
    if (err := validate_name(name)):
        errors["name"] = err
    values["name"] = name

    phone = form.get("phone", "").strip()
    if phone and not PHONE_RE.match(phone):
        errors["phone"] = "Enter a valid phone number (7-15 digits, optional +)."
    values["phone"] = phone or None

    gender = form.get("gender", "").strip()
    if gender and gender not in genders:
        errors["gender"] = "Choose a value from the list."
    values["gender"] = gender or None

    department = form.get("department", "").strip()
    if department and department not in departments:
        errors["department"] = "Choose a department from the list."
    values["department"] = department or None

    year = form.get("graduation_year", "").strip()
    if year and (not year.isdigit() or int(year) not in graduation_years()):
        errors["graduation_year"] = "Choose a valid graduation year."
    values["graduation_year"] = int(year) if year.isdigit() and int(year) in graduation_years() else None

    skills = " ".join(form.get("programming_skills", "").split())
    if len(skills) > 255:
        errors["programming_skills"] = "Keep the list under 255 characters."
    values["programming_skills"] = skills or None

    for key in NUMERIC_PROFILE_FIELDS:
        raw = form.get(key, "").strip()
        if raw == "":
            values[key] = None
            continue
        value, err = parse_value(key, raw)
        if err:
            errors[key] = err
        values[key] = value
    return values, errors


def missing_prediction_fields(profile):
    """Human readable list of model inputs the student still has to fill in."""
    from ml.features import label
    return [label(f) for f in FEATURES if getattr(profile, f) is None]
