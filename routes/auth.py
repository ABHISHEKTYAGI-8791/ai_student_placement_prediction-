"""Registration, student login, admin login, logout."""
from datetime import datetime

from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for
from sqlalchemy.exc import SQLAlchemyError

from extensions import db
from database.models import StudentProfile, User
from utils.auth import current_user, is_safe_next, login_user
from utils.validation import graduation_years, validate_registration

auth_bp = Blueprint("auth", __name__)


def _landing_for(user):
    return url_for("admin.dashboard" if user.is_admin else "student.dashboard")


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    if current_user():
        return redirect(_landing_for(current_user()))
    departments = current_app.config["DEPARTMENTS"]
    values, errors = {}, {}
    if request.method == "POST":
        values, errors = validate_registration(request.form, departments)
        if not errors and User.query.filter_by(email=values["email"]).first():
            errors["email"] = "An account with this email already exists. Try logging in."
        if not errors:
            try:
                user = User(name=values["name"], email=values["email"], role="student")
                user.set_password(request.form["password"])
                db.session.add(user)
                db.session.flush()
                db.session.add(StudentProfile(
                    user_id=user.id, department=values["department"] or None,
                    graduation_year=int(values["graduation_year"]) if values["graduation_year"] else None))
                db.session.commit()
            except SQLAlchemyError:
                db.session.rollback()
                flash("We could not create your account because of a database problem. Please try again.", "danger")
                return render_template("register.html", values=values, errors=errors, departments=departments,
                                       years=graduation_years()), 500
            login_user(user)
            flash("Welcome! Your account is ready. Complete your profile to get your first prediction.", "success")
            return redirect(url_for("student.edit_profile"))
        flash("Please fix the highlighted fields.", "danger")
    return render_template("register.html", values=values, errors=errors, departments=departments, years=graduation_years())


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user():
        return redirect(_landing_for(current_user()))
    email = ""
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = User.query.filter_by(email=email).first() if email else None
        if not email or not password:
            flash("Enter your email and password.", "danger")
        elif user is None or not user.check_password(password):
            flash("Invalid email or password.", "danger")
        elif not user.is_active:
            flash("This account has been disabled. Contact the administrator.", "danger")
        elif user.is_admin:
            flash("This is an administrator account. Please use the Admin login.", "warning")
            return redirect(url_for("auth.admin_login"))
        else:
            user.last_login = datetime.now()
            db.session.commit()
            login_user(user)
            flash(f"Welcome back, {user.name.split()[0]}!", "success")
            target = request.args.get("next")
            return redirect(target if is_safe_next(target) else url_for("student.dashboard"))
    return render_template("login.html", email=email, demo_email=current_app.config["DEMO_STUDENT_EMAIL"])


@auth_bp.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if current_user():
        return redirect(_landing_for(current_user()))
    email = ""
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = User.query.filter_by(email=email).first() if email else None
        if not email or not password:
            flash("Enter your email and password.", "danger")
        elif user is None or not user.check_password(password) or not user.is_admin:
            flash("Invalid administrator credentials.", "danger")
        else:
            user.last_login = datetime.now()
            db.session.commit()
            login_user(user)
            flash("Signed in as administrator.", "success")
            target = request.args.get("next")
            return redirect(target if is_safe_next(target) else url_for("admin.dashboard"))
    return render_template("admin_login.html", email=email)


@auth_bp.route("/logout", methods=["POST"])
def logout():
    from flask import session
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("auth.login"))
