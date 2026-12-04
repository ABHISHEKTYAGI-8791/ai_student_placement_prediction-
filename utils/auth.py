"""Session-based authentication helpers and role-based access decorators."""
from functools import wraps

from flask import abort, flash, g, jsonify, redirect, request, session, url_for

from extensions import db
from database.models import User


def current_user():
    """The logged-in User (cached for the request) or None."""
    if "user" in g:
        return g.user
    user_id = session.get("user_id")
    user = db.session.get(User, user_id) if user_id else None
    if user is not None and not user.is_active:
        user = None
    if user is None and user_id:
        session.clear()             # stale / disabled account
    g.user = user
    return user


def login_user(user):
    """Start a fresh session for `user` (clearing the old one prevents session fixation)."""
    session.clear()
    session["user_id"] = user.id
    session["role"] = user.role
    session.permanent = True


def is_safe_next(target):
    """Only allow redirects to paths inside this site."""
    return bool(target) and target.startswith("/") and not target.startswith("//") and "\\" not in target


def _wants_json():
    return request.path.startswith("/api/")


def _deny_anonymous(admin_area):
    if _wants_json():
        return jsonify({"error": "Authentication required. Please log in."}), 401
    flash("Please log in to continue.", "warning")
    endpoint = "auth.admin_login" if admin_area else "auth.login"
    return redirect(url_for(endpoint, next=request.full_path.rstrip("?") if request.method == "GET" else None))


def login_required(view):
    """Any logged-in user (student or admin)."""
    @wraps(view)
    def wrapped(*args, **kwargs):
        if current_user() is None:
            return _deny_anonymous(admin_area=False)
        return view(*args, **kwargs)
    return wrapped


def student_required(view):
    """Students only. Admins are sent to their own dashboard."""
    @wraps(view)
    def wrapped(*args, **kwargs):
        user = current_user()
        if user is None:
            return _deny_anonymous(admin_area=False)
        if user.is_admin:
            if _wants_json():
                return jsonify({"error": "This endpoint is for student accounts."}), 403
            flash("That page is for student accounts. You are signed in as an administrator.", "info")
            return redirect(url_for("admin.dashboard"))
        return view(*args, **kwargs)
    return wrapped


def admin_required(view):
    """Administrators only. Students get a 403 page, anonymous visitors go to the admin login."""
    @wraps(view)
    def wrapped(*args, **kwargs):
        user = current_user()
        if user is None:
            return _deny_anonymous(admin_area=True)
        if not user.is_admin:
            abort(403)
        return view(*args, **kwargs)
    return wrapped
