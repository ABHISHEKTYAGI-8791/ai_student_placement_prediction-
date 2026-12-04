"""
PlacementAI - Streamlit entrypoint styled and structured after the Flask web UI.

Run locally:
    streamlit run streamlit_app.py
"""
from contextlib import contextmanager
from datetime import datetime
from html import escape
import os

import pandas as pd
import streamlit as st

import config  # noqa: F401 - loads .env before app import
from config import Config
from database.models import Dataset, Prediction, StudentProfile, User
from extensions import db
from ml import insights, paths, predict
from ml.eda import compute_eda_cached
from ml.features import EXTRA_PROFILE_SPECS, FEATURE_SPECS, FEATURES, TARGET, format_value
from ml.preprocess import DatasetError, load_clean_dataset, read_csv_safely, validate_dataframe
from services import chatbot_service, prediction_service, training_service
from utils.ai_client import AIClientError, is_configured
from utils.report_pdf import build_report_pdf
from utils.validation import validate_profile, validate_registration

st.set_page_config(
    page_title="AI Placement Prediction | PlacementAI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="auto",
)

THEMES = {
    "Ocean Blue": dict(bg="#f1f6fb", surface="#ffffff", surface_alt="#eef5fa", text="#0f172a", muted="#5b7186",
                       border="#dbe7f0", primary="#2563eb", primary_700="#1d4ed8", primary_50="#eff6ff",
                       accent="#0891b2", sidebar="#0c2340", sidebar_text="#bcd4ea"),
    "Purple": dict(bg="#f6f4fd", surface="#ffffff", surface_alt="#f3f0fb", text="#1e1b2e", muted="#6b6580",
                   border="#e4ddf5", primary="#7c3aed", primary_700="#6d28d9", primary_50="#f5f3ff",
                   accent="#a855f7", sidebar="#1e1b4b", sidebar_text="#ddd6fe"),
    "Emerald Green": dict(bg="#f1faf5", surface="#ffffff", surface_alt="#eafbf2", text="#0f2a1f", muted="#5c7a6c",
                          border="#d7ecdf", primary="#059669", primary_700="#047857", primary_50="#ecfdf5",
                          accent="#10b981", sidebar="#052e24", sidebar_text="#bbf7d0"),
    "Sunset Orange": dict(bg="#fff8f3", surface="#ffffff", surface_alt="#fff1e6", text="#431407", muted="#92532f",
                          border="#fde0c6", primary="#ea580c", primary_700="#c2410c", primary_50="#fff7ed",
                          accent="#f59e0b", sidebar="#3a1205", sidebar_text="#fed7aa"),
    "Rose Pink": dict(bg="#fff5f8", surface="#ffffff", surface_alt="#ffe9f0", text="#4a0d24", muted="#9d5d75",
                      border="#fbd5e3", primary="#e11d48", primary_700="#be123c", primary_50="#fff1f3",
                      accent="#f472b6", sidebar="#4a0d24", sidebar_text="#fbcfe8"),
    "Cyan": dict(bg="#f0fdff", surface="#ffffff", surface_alt="#e3fbff", text="#043139", muted="#4b7c85",
                 border="#c9f1f7", primary="#0891b2", primary_700="#0e7490", primary_50="#ecfeff",
                 accent="#06b6d4", sidebar="#042f36", sidebar_text="#a5f3fc"),
}


def _sync_secrets_to_env():
    try:
        for key in ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_API_URL", "GEMINI_TIMEOUT", "GEMINI_MAX_OUTPUT_TOKENS"):
            if key not in os.environ and key in st.secrets:
                os.environ[key] = str(st.secrets[key])
    except Exception:
        pass


@st.cache_resource(show_spinner="Preparing PlacementAI database and ML models...")
def _get_backend_app():
    from app import create_app
    return create_app()


@contextmanager
def _db_ctx():
    app = _get_backend_app()
    with app.app_context():
        try:
            yield app
        finally:
            db.session.remove()


def _init_session():
    defaults = {
        "route": "landing",
        "user_id": None,
        "theme_name": "Ocean Blue",
        "chat_history": [],
        "selected_prediction_id": None,
        "selected_student_id": None,
        "flash": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _set_route(route, **extra):
    st.session_state["route"] = route
    for k, v in extra.items():
        st.session_state[k] = v


def _demo_login(demo_email):
    with _db_ctx():
        user = User.query.filter_by(email=demo_email.lower()).first()
        if user:
            user.last_login = datetime.now()
            db.session.commit()
            st.session_state["user_id"] = user.id
            st.session_state["chat_history"] = []
            st.session_state["route"] = "admin_dashboard" if user.is_admin else "dashboard"


def _logout():
    st.session_state["user_id"] = None
    st.session_state["chat_history"] = []
    st.session_state["route"] = "landing"


def _inject_css(logged_in):
    t = THEMES.get(st.session_state.get("theme_name", "Ocean Blue"), THEMES["Ocean Blue"])
    hide_sidebar = (
        "[data-testid='stSidebar'], [data-testid='collapsedControl'] { display: none !important; }"
        if not logged_in
        else ""
    )
    st.markdown(
        f"""
        <style>
        :root {{
          --bg: {t['bg']}; --surface: {t['surface']}; --surface-alt: {t['surface_alt']};
          --text: {t['text']}; --muted: {t['muted']}; --border: {t['border']};
          --primary: {t['primary']}; --primary-700: {t['primary_700']}; --primary-50: {t['primary_50']};
          --accent: {t['accent']}; --sidebar: {t['sidebar']}; --sidebar-text: {t['sidebar_text']};
          --success: #16a34a; --success-50: #ecfdf5; --warning: #d97706; --warning-50: #fffbeb;
          --danger: #dc2626; --danger-50: #fef2f2; --info: #0284c7; --info-50: #f0f9ff;
        }}
        .stApp {{ background: var(--bg); color: var(--text); font-family: "Segoe UI", Inter, system-ui, sans-serif; }}
        header[data-testid="stHeader"] {{ background: transparent; }}
        .block-container {{ padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1260px; }}
        {hide_sidebar}
        [data-testid="stSidebar"] {{ background: var(--sidebar); color: var(--sidebar-text); }}
        [data-testid="stSidebar"] * {{ color: var(--sidebar-text); }}
        [data-testid="stSidebar"] .stButton > button {{
          background: transparent; border: 1px solid rgba(255,255,255,0.08);
          color: var(--sidebar-text); justify-content: flex-start; text-align: left;
          border-radius: 10px; font-weight: 500;
        }}
        [data-testid="stSidebar"] .stButton > button:hover {{
          background: rgba(255,255,255,0.08); color: #fff; border-color: rgba(255,255,255,0.18);
        }}
        [data-testid="stSidebar"] .stButton > button[kind="primary"] {{
          background: linear-gradient(90deg, var(--primary), #6366f1);
          color: #fff; border: none; box-shadow: 0 4px 12px rgba(79,70,229,.35);
        }}
        .pa-brand {{ display:flex; align-items:center; gap:.65rem; font-weight:800; font-size:1.15rem; color:var(--text); }}
        .pa-brand-dark {{ display:flex; align-items:center; gap:.65rem; font-weight:700; font-size:1.1rem; color:#fff; margin-bottom:.6rem; }}
        .pa-mark {{ width:36px; height:36px; border-radius:10px; background:linear-gradient(135deg,var(--primary),var(--accent));
          display:inline-grid; place-items:center; color:#fff; font-weight:800; }}
        .pa-sub {{ display:block; font-size:.68rem; font-weight:500; color:#94a3b8; letter-spacing:.06em; text-transform:uppercase; }}
        .pa-nav-sec {{ padding:.7rem .2rem .2rem; font-size:.7rem; letter-spacing:.09em; text-transform:uppercase; color:#64748b !important; font-weight:700; }}
        .pa-side-note {{ margin-top:1rem; padding:.8rem .9rem; border-radius:12px; background:rgba(255,255,255,.06); font-size:.78rem; color:#94a3b8 !important; line-height:1.45; }}
        .pa-card {{ background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:1.2rem 1.35rem;
          box-shadow:0 1px 2px rgba(15,23,42,.06); margin-bottom:1rem; }}
        .pa-badge {{ display:inline-block; padding:.24rem .65rem; border-radius:999px; font-size:.78rem; font-weight:600;
          background:var(--primary-50); color:var(--primary); margin-bottom:.6rem; }}
        .pa-badge-ok {{ background:var(--success-50); color:var(--success); }}
        .pa-badge-warn {{ background:var(--warning-50); color:var(--warning); }}
        .pa-badge-bad {{ background:var(--danger-50); color:var(--danger); }}
        .pa-hero-title {{ font-size:2.35rem; font-weight:800; line-height:1.15; letter-spacing:-.02em; margin:.3rem 0 .8rem; color:var(--text); }}
        .pa-hero-title span {{ color:var(--primary); }}
        .pa-lead {{ color:var(--muted); font-size:1.03rem; line-height:1.55; margin-bottom:1rem; }}
        .pa-notice {{ display:flex; gap:.6rem; align-items:flex-start; padding:.78rem 1rem; border-radius:12px;
          background:var(--info-50); border:1px solid #bae6fd; color:#0c4a6e; font-size:.87rem; margin:.75rem 0 1rem; }}
        .pa-stat-label {{ font-size:.78rem; color:var(--muted); font-weight:700; text-transform:uppercase; letter-spacing:.05em; }}
        .pa-stat-val {{ font-size:1.65rem; font-weight:800; line-height:1.2; margin:.15rem 0; color:var(--text); }}
        .pa-stat-sub {{ font-size:.8rem; color:var(--muted); }}
        .pa-auth-side {{ background:linear-gradient(155deg,var(--sidebar) 0%, var(--primary) 100%); color:#fff;
          padding:2rem 1.75rem; border-radius:16px; min-height:360px; }}
        .pa-auth-side h1 {{ color:#fff; font-size:1.75rem; margin:1rem 0 .6rem; }}
        .pa-auth-side p, .pa-auth-side li {{ color:rgba(255,255,255,.88); font-size:.94rem; }}
        .pa-demo-box {{ background:var(--primary-50); border:1px dashed var(--primary); border-radius:12px; padding:.9rem 1rem; font-size:.86rem; margin-top:.75rem; }}
        .pa-chip {{ display:inline-block; padding:.22rem .6rem; border-radius:999px; background:var(--primary-50); color:var(--primary); font-size:.78rem; font-weight:600; margin:.15rem; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _nav(route, **extra):
    _set_route(route, **extra)
    st.rerun()


def _show_flash():
    msg = st.session_state.pop("flash", None)
    if msg:
        kind, text = msg
        if kind == "success":
            st.success(text)
        elif kind == "danger":
            st.error(text)
        else:
            st.info(text)


# ------------------------------------------------------------------ Public Landing & Auth Views
def _render_landing():
    c_brand, c_sp, c_admin, c_login, c_reg = st.columns([3, 3, 1.1, 1.4, 1.2])
    c_brand.markdown(
        '<div class="pa-brand"><span class="pa-mark">📈</span><span>PlacementAI</span></div>',
        unsafe_allow_html=True,
    )
    if c_admin.button("Admin", key="pub_admin", width="stretch", on_click=_set_route, args=("admin_login",)):
        pass
    if c_login.button("Student Login", key="pub_login", width="stretch", on_click=_set_route, args=("login",)):
        pass
    if c_reg.button("Register", key="pub_reg", type="primary", width="stretch", on_click=_set_route, args=("register",)):
        pass

    st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.markdown(
            """
            <span class="pa-badge">AI · Machine Learning · Python</span>
            <div class="pa-hero-title">Know where you stand, and <span>how to improve</span> your placement chances.</div>
            <p class="pa-lead">An AI-based placement prediction and career recommendation system. Enter your academic profile,
            get an ML-based placement estimate, discover your skill gaps and test "what if" improvements.</p>
            """,
            unsafe_allow_html=True,
        )
        b1, b2, _ = st.columns([1.1, 1.1, 1.2])
        b1.button("Get started →", key="hero_reg", type="primary", width="stretch", on_click=_set_route, args=("register",))
        b2.button("Student login", key="hero_login", width="stretch", on_click=_set_route, args=("login",))
        st.markdown(
            '<div class="pa-notice"><span>ℹ️</span><span><b>Demo project:</b> the model is trained on a <strong>synthetic</strong> dataset. Predictions are ML estimates for education, not real placement statistics or guarantees.</span></div>',
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            """
            <div class="pa-card">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:.8rem;">
                <b>Placement estimate</b>
                <span class="pa-badge pa-badge-ok" style="margin:0;">Likely placed</span>
              </div>
              <div style="display:flex;align-items:center;gap:1.1rem;">
                <svg width="126" height="126" viewBox="0 0 42 42" aria-hidden="true">
                  <circle cx="21" cy="21" r="15.9" fill="none" stroke="#e8ecf3" stroke-width="4"/>
                  <circle cx="21" cy="21" r="15.9" fill="none" stroke="#2563eb" stroke-width="4" stroke-dasharray="82 18" stroke-linecap="round" transform="rotate(-90 21 21)"/>
                  <text x="21" y="23.5" text-anchor="middle" font-size="8" font-weight="700" fill="#0f172a">82%</text>
                </svg>
                <div style="font-size:.88rem;line-height:1.55;">
                  <b>Sample factors</b><br>
                  <span style="color:var(--muted);">+ Strong CGPA<br>+ Internship experience<br>+ Good project count<br>- DSA needs practice</span>
                </div>
              </div>
              <div style="margin-top:.8rem;font-size:.8rem;color:var(--muted);">Example only. Your own estimate appears after you complete your profile.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Everything you need in one dashboard")
    st.caption("From prediction to preparation, built with Python, scikit-learn and PlacementAI.")
    features = [
        ("⚡", "AI Placement Prediction", "Logistic Regression, Decision Tree, Random Forest and Gradient Boosting are trained and compared. You get a probability, risk level and the factors behind it."),
        ("🎯", "Skill Gap Analysis", "See current vs target level for programming, DSA, communication and more, with your top 3 areas to improve."),
        ("🎚️", "What-If Simulator", "Change CGPA, projects, internships or skills and see how the model estimate reacts, without any guarantees."),
        ("💼", "Career Recommendations", "Personalised advice generated from your actual profile plus role suggestions that fit your skills."),
        ("📊", "EDA & Model Insights", "Explore placement trends, correlations and model metrics (accuracy, precision, recall, F1, confusion matrix)."),
        ("🛡️", "Secure & Role-based", "Hashed passwords, separate student and admin workspaces, prediction history and PDF reports."),
    ]
    for row_start in (0, 3):
        cols = st.columns(3)
        for col, (ico, title, desc) in zip(cols, features[row_start : row_start + 3]):
            col.markdown(
                f'<div class="pa-card"><h4>{ico} {title}</h4><p style="font-size:.88rem;color:var(--muted);margin:0;">{desc}</p></div>',
                unsafe_allow_html=True,
            )

    st.markdown("### How it works")
    s1, s2, s3 = st.columns(3)
    s1.markdown('<div class="pa-card"><h4>1. Create your profile</h4><p style="font-size:.88rem;color:var(--muted);margin:0;">Register or sign in with the demo student account and fill in academics, skills and experience.</p></div>', unsafe_allow_html=True)
    s2.markdown('<div class="pa-card"><h4>2. Run the prediction</h4><p style="font-size:.88rem;color:var(--muted);margin:0;">The active ML model estimates your placement probability and explains the top drivers.</p></div>', unsafe_allow_html=True)
    s3.markdown('<div class="pa-card"><h4>3. Improve & export</h4><p style="font-size:.88rem;color:var(--muted);margin:0;">Use Skill Gap, What-If Simulator, AI Career Assistant and download your PDF report.</p></div>', unsafe_allow_html=True)


def _render_login(admin_mode=False):
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        heading = "Admin Portal" if admin_mode else "Predict. Prepare. Get placed."
        sub = (
            "Manage student records, datasets, model training and evaluations."
            if admin_mode
            else "Sign in to see your placement estimate, skill gaps and personalised recommendations."
        )
        st.markdown(
            f"""
            <div class="pa-auth-side">
              <div style="font-weight:800;font-size:1.2rem;">📈 PlacementAI</div>
              <h1>{heading}</h1>
              <p>{sub}</p>
              <ul style="padding-left:1.1rem;line-height:1.8;">
                <li>ML-based placement probability with explanations</li>
                <li>Skill gap analysis and top areas to improve</li>
                <li>What-if simulator & AI Career Assistant</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        _show_flash()
        title = "Administrator Login" if admin_mode else "Welcome back"
        st.subheader(title)
        st.caption("Sign in to your administrator account." if admin_mode else "Sign in to your student account.")

        email_key = "login_admin_email" if admin_mode else "login_student_email"
        pass_key = "login_admin_pass" if admin_mode else "login_student_pass"
        demo_email = Config.ADMIN_EMAIL if admin_mode else Config.DEMO_STUDENT_EMAIL
        demo_pass = Config.ADMIN_PASSWORD if admin_mode else Config.DEMO_STUDENT_PASSWORD

        with st.form("login_form"):
            email = st.text_input("Email", value=st.session_state.get(email_key, ""), placeholder="you@college.edu", key=f"f_{email_key}")
            password = st.text_input("Password", value=st.session_state.get(pass_key, ""), type="password", key=f"f_{pass_key}")
            submitted = st.form_submit_button("Sign in", type="primary", width="stretch")

        if submitted:
            with _db_ctx():
                user = User.query.filter_by(email=email.strip().lower()).first()
                expected_role = "admin" if admin_mode else "student"
                if user is None or user.role != expected_role or not user.check_password(password):
                    st.error("Invalid email or password.")
                elif not user.is_active:
                    st.error("This account is disabled.")
                else:
                    user.last_login = datetime.now()
                    db.session.commit()
                    st.session_state["user_id"] = user.id
                    st.session_state["chat_history"] = []
                    _nav("admin_dashboard" if user.is_admin else "dashboard")

        st.markdown(
            f'<div class="pa-demo-box"><b>Local demo account</b><br>Email <code>{escape(demo_email)}</code> · Password <code>{escape(demo_pass)}</code></div>',
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns(3)
        c1.button("Fill & Sign in (Demo)", key="demo_fill_btn", width="stretch", on_click=_demo_login, args=(demo_email,))
        c2.button(
            "Student Login" if admin_mode else "Create Account",
            key="alt_auth_btn", width="stretch",
            on_click=_set_route, args=("login" if admin_mode else "register",),
        )
        c3.button("← Back to home", key="back_home_btn", width="stretch", on_click=_set_route, args=("landing",))


def _render_register():
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.markdown(
            """
            <div class="pa-auth-side">
              <div style="font-weight:800;font-size:1.2rem;">📈 PlacementAI</div>
              <h1>Start tracking your readiness.</h1>
              <p>Create your student profile and get your instant ML placement estimate.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.subheader("Create student account")
        with st.form("register_form"):
            name = st.text_input("Full Name", key="reg_name")
            email = st.text_input("Email", key="reg_email")
            password = st.text_input("Password", type="password", key="reg_password")
            confirm = st.text_input("Confirm Password", type="password", key="reg_confirm")
            submitted = st.form_submit_button("Create account", type="primary", width="stretch")

        if submitted:
            values, errors = validate_registration(
                {"name": name, "email": email, "password": password, "confirm_password": confirm},
                Config.DEPARTMENTS,
            )
            if errors:
                for msg in errors.values():
                    st.error(msg)
            else:
                with _db_ctx():
                    if User.query.filter_by(email=values["email"]).first():
                        st.error("An account with this email already exists.")
                    else:
                        user = User(name=values["name"], email=values["email"], role="student")
                        user.set_password(password)
                        db.session.add(user)
                        db.session.flush()
                        db.session.add(StudentProfile(user_id=user.id))
                        db.session.commit()
                        st.session_state["user_id"] = user.id
                        st.session_state["flash"] = ("success", "Account created! Complete your profile to run a prediction.")
                        _nav("profile_edit")

        c1, c2 = st.columns(2)
        c1.button("Already have an account? Login", key="reg_to_login", width="stretch", on_click=_set_route, args=("login",))
        c2.button("← Back to home", key="reg_to_home", width="stretch", on_click=_set_route, args=("landing",))


# ------------------------------------------------------------------ Sidebar & Topbar
def _render_shell_sidebar(user_info):
    cur_route = st.session_state["route"]
    is_admin = user_info["is_admin"]
    st.sidebar.markdown(
        '<div class="pa-brand-dark"><span class="pa-mark">📈</span><span>PlacementAI<span class="pa-sub">Placement Intelligence</span></span></div>',
        unsafe_allow_html=True,
    )

    if is_admin:
        sections = [
            ("Administration", [("Dashboard", "admin_dashboard"), ("Students", "admin_students"), ("Predictions", "admin_predictions")]),
            ("Machine learning", [("Datasets", "admin_datasets"), ("Models & Metrics", "admin_models"), ("EDA Insights", "eda")]),
        ]
    else:
        sections = [
            ("Overview", [("Dashboard", "dashboard"), ("My Profile", "profile"), ("AI Career Assistant", "chatbot")]),
            ("Placement AI", [("Run Prediction", "prediction"), ("Prediction History", "history"),
                              ("Skill Gap Analysis", "skill_gap"), ("What-If Simulator", "simulator"),
                              ("Career Guide", "career_guide")]),
            ("Insights", [("EDA Insights", "eda"), ("My Report", "report")]),
        ]

    for sec_title, items in sections:
        st.sidebar.markdown(f'<div class="pa-nav-sec">{sec_title}</div>', unsafe_allow_html=True)
        for label, route_key in items:
            btn_type = "primary" if cur_route == route_key else "secondary"
            st.sidebar.button(
                label, key=f"nav_{route_key}", type=btn_type, width="stretch",
                on_click=_set_route, args=(route_key,),
            )

    st.sidebar.markdown("---")
    theme_names = list(THEMES.keys())
    selected_theme = st.sidebar.selectbox(
        "Theme Color",
        theme_names,
        index=theme_names.index(st.session_state.get("theme_name", "Ocean Blue")),
        key="theme_select_box",
    )
    if selected_theme != st.session_state["theme_name"]:
        st.session_state["theme_name"] = selected_theme
        st.rerun()

    st.sidebar.button("Logout", key="nav_logout", width="stretch", on_click=_logout)

    st.sidebar.markdown(
        '<div class="pa-side-note"><strong>Demo notice:</strong> the model is trained on a <strong>synthetic</strong> dataset. Predictions are ML estimates for educational use, not guarantees.</div>',
        unsafe_allow_html=True,
    )


def _render_topbar(page_title, user_info):
    c1, c2 = st.columns([3, 1.2])
    c1.caption(f"PlacementAI  ·  {page_title}")
    role_txt = "Administrator" if user_info["is_admin"] else "Student"
    c2.markdown(
        f'<div style="text-align:right;font-size:.86rem;"><b>{escape(user_info["name"])}</b> <span style="color:var(--muted);">({role_txt})</span></div>',
        unsafe_allow_html=True,
    )
    _show_flash()


# ------------------------------------------------------------------ Student Views
def _get_or_create_profile(user):
    if user.profile is None:
        prof = StudentProfile(user_id=user.id)
        db.session.add(prof)
        db.session.commit()
        return prof
    return user.profile


def _view_student_dashboard(user_id):
    with _db_ctx():
        user = db.session.get(User, user_id)
        profile = _get_or_create_profile(user)
        latest = prediction_service.latest_prediction(user.id)
        ready = profile.is_ready_for_prediction()
        completion = profile.completion_percent()
        stale = bool(latest and profile.updated_at and latest.created_at and profile.updated_at > latest.created_at)
        p_dict = profile.as_dict()
        strength = insights.profile_strength(p_dict) if ready else None
        s_label = insights.strength_label(strength) if strength is not None else "Complete your profile"
        sk_score = insights.skill_score(p_dict) if ready else None
        chart_data = prediction_service.build_dashboard_data(profile, latest) if ready else None
        first_name = user.name.split()[0]
        latest_snap = (
            dict(
                id=latest.id, status=latest.status, probability=latest.probability,
                predicted_placed=latest.predicted_placed, risk_level=latest.risk_level,
                model_name=latest.model_name, created_at=latest.created_at,
            )
            if latest
            else None
        )
        skills_text = profile.programming_skills or ""
        skill_bars = [
            ("Technical", profile.technical_skill), ("DSA", profile.dsa_skill),
            ("Problem solving", profile.problem_solving), ("Communication", profile.communication),
            ("Aptitude", profile.aptitude), ("Interview", profile.interview_skill),
        ]
        kpis = dict(cgpa=profile.cgpa, projects=profile.projects, internships=profile.internships, certifications=profile.certifications)

    h1, b1, b2, b3 = st.columns([3, 1.1, 1.3, 1.2])
    h1.markdown(f"## Welcome, {escape(first_name)} 👋")
    h1.caption("Your placement readiness at a glance.")
    b1.button("Edit profile", key="dash_edit_prof", width="stretch", on_click=_set_route, args=("profile_edit",))
    b2.button("AI Career Assistant", key="dash_chat", width="stretch", on_click=_set_route, args=("chatbot",))
    b3.button("⚡ Run prediction", key="dash_run_pred", type="primary", width="stretch", on_click=_set_route, args=("prediction",))

    if not ready:
        st.warning(f"Your profile is {completion}% complete. Fill in all academic, skill and experience fields to unlock predictions.")
    elif stale:
        st.info("Your profile changed after your latest prediction. Run a new prediction to refresh these numbers.")

    c1, c2, c3, c4 = st.columns(4)
    prob_txt = f"{latest_snap['probability']:.1f}%" if latest_snap else "-"
    prob_sub = f"ML estimate · {latest_snap['created_at'].strftime('%d %b')}" if latest_snap else "No prediction yet"
    status_txt = latest_snap["status"].title() if latest_snap else "-"
    risk_sub = f"{latest_snap['risk_level']} risk" if latest_snap else "Run your first prediction"
    c1.markdown(f'<div class="pa-card"><div class="pa-stat-label">Placement probability</div><div class="pa-stat-val">{prob_txt}</div><div class="pa-stat-sub">{prob_sub}</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="pa-card"><div class="pa-stat-label">Placement status</div><div class="pa-stat-val" style="font-size:1.15rem">{status_txt}</div><div class="pa-stat-sub">{risk_sub}</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="pa-card"><div class="pa-stat-label">Profile strength</div><div class="pa-stat-val">{int(round(strength)) if strength is not None else "-"}<small style="font-size:.9rem;color:var(--muted)">/100</small></div><div class="pa-stat-sub">{s_label}</div></div>', unsafe_allow_html=True)
    c4.markdown(f'<div class="pa-card"><div class="pa-stat-label">Skill score</div><div class="pa-stat-val">{int(round(sk_score)) if sk_score is not None else "-"}<small style="font-size:.9rem;color:var(--muted)">/100</small></div><div class="pa-stat-sub">Average of 7 skill ratings</div></div>', unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("CGPA", f"{kpis['cgpa']:.2f}" if kpis["cgpa"] is not None else "-")
    k2.metric("Projects", kpis["projects"] if kpis["projects"] is not None else "-")
    k3.metric("Internships", kpis["internships"] if kpis["internships"] is not None else "-")
    k4.metric("Certifications", kpis["certifications"] if kpis["certifications"] is not None else "-")

    st.markdown(f"**Profile completion:** {completion}%")
    st.progress(completion / 100.0)

    if ready and chart_data:
        ch1, ch2 = st.columns(2)
        with ch1:
            st.markdown("#### Academic performance")
            st.bar_chart(pd.DataFrame({"Score": chart_data["academic"]["values"]}, index=chart_data["academic"]["labels"]))
        with ch2:
            st.markdown("#### Skill performance (You vs Target)")
            st.bar_chart(pd.DataFrame({"You": chart_data["skills"]["current"], "Target": chart_data["skills"]["target"]}, index=chart_data["skills"]["labels"]))

        ch3, ch4 = st.columns(2)
        with ch3:
            st.markdown("#### Experience vs Average Placed Student")
            st.bar_chart(pd.DataFrame({"You": chart_data["experience"]["yours"], "Avg placed": chart_data["experience"]["placed_avg"]}, index=chart_data["experience"]["labels"]))
        with ch4:
            st.markdown("#### Placement probability trend")
            if len(chart_data["history"]["values"]) > 1:
                st.line_chart(pd.DataFrame({"Probability %": chart_data["history"]["values"]}, index=chart_data["history"]["labels"]))
            else:
                st.info("Run more predictions to see your trend chart.")

    b_left, b_right = st.columns(2)
    with b_left:
        st.markdown("#### Skills summary")
        if skills_text:
            chips = "".join(f'<span class="pa-chip">{escape(s.strip())}</span>' for s in skills_text.split(",") if s.strip())
            st.markdown(chips, unsafe_allow_html=True)
        if ready:
            for lbl, val in skill_bars:
                st.caption(f"{lbl}: **{val}/10**")
                st.progress((val or 0) / 10.0)
    with b_right:
        st.markdown("#### Latest prediction")
        if latest_snap:
            badge_cls = "pa-badge-ok" if latest_snap["predicted_placed"] else "pa-badge-bad"
            st.markdown(
                f'<div class="pa-card"><span class="pa-badge {badge_cls}">{latest_snap["status"]}</span>'
                f'<p><b>Probability:</b> {latest_snap["probability"]:.1f}% · <b>Model:</b> {escape(latest_snap["model_name"])} · '
                f'<b>Date:</b> {latest_snap["created_at"].strftime("%d %b %Y")}</p>'
                f'<p style="font-size:.82rem;color:var(--muted);margin:0;">ML estimate from synthetic demo data, not a guarantee.</p></div>',
                unsafe_allow_html=True,
            )
            a1, a2 = st.columns(2)
            a1.button("View Report", key="dash_view_rep", width="stretch", on_click=_set_route, args=("report",), kwargs={"selected_prediction_id": latest_snap["id"]})
            a2.button("What-If Simulator", key="dash_sim", width="stretch", on_click=_set_route, args=("simulator",))


def _view_profile(user_id, edit_mode=False):
    with _db_ctx():
        user = db.session.get(User, user_id)
        prof = _get_or_create_profile(user)
        p_data = {c: getattr(prof, c) for c in prof.COMPLETION_FIELDS}
        user_name = user.name
        user_email = user.email
        completion = prof.completion_percent()

    if not edit_mode:
        h1, h2 = st.columns([3, 1])
        h1.markdown("## My Profile")
        h2.button("Edit Profile", key="prof_edit_btn", type="primary", width="stretch", on_click=_set_route, args=("profile_edit",))
        st.markdown(f"**Name:** {escape(user_name)} · **Email:** {escape(user_email)} · **Completion:** {completion}%")
        for group_name in ("Academic", "Experience", "Skills"):
            st.markdown(f"#### {group_name}")
            cols = st.columns(3)
            items = [(k, s) for k, s in FEATURE_SPECS.items() if s["group"] == group_name]
            for idx, (k, s) in enumerate(items):
                cols[idx % 3].metric(s["label"], format_value(k, p_data.get(k)))
        return

    st.markdown("## Edit Profile")
    with st.form("profile_form"):
        name = st.text_input("Full Name", value=user_name)
        c1, c2, c3, c4 = st.columns(4)
        phone = c1.text_input("Phone", value=p_data.get("phone") or "")
        gender = c2.selectbox("Gender", Config.GENDERS, index=Config.GENDERS.index(p_data["gender"]) if p_data.get("gender") in Config.GENDERS else 0)
        department = c3.selectbox("Department", Config.DEPARTMENTS, index=Config.DEPARTMENTS.index(p_data["department"]) if p_data.get("department") in Config.DEPARTMENTS else 0)
        graduation_year = c4.text_input("Graduation Year", value=str(p_data.get("graduation_year") or 2027))
        programming_skills = st.text_input("Programming Skills", value=p_data.get("programming_skills") or "")

        form_vals = {
            "name": name, "phone": phone, "gender": gender, "department": department,
            "graduation_year": graduation_year, "programming_skills": programming_skills,
        }
        for group_name in ("Academic", "Experience", "Skills"):
            st.markdown(f"#### {group_name}")
            cols = st.columns(3)
            items = [(k, s) for k, s in FEATURE_SPECS.items() if s["group"] == group_name]
            if group_name == "Skills":
                items.append(("programming_rating", EXTRA_PROFILE_SPECS["programming_rating"]))
            elif group_name == "Experience":
                items.append(("work_experience_months", EXTRA_PROFILE_SPECS["work_experience_months"]))
            for idx, (k, spec) in enumerate(items):
                cur = p_data.get(k)
                default_val = cur if cur is not None else spec["min"]
                if spec["kind"] == "int":
                    form_vals[k] = cols[idx % 3].number_input(spec["label"], min_value=int(spec["min"]), max_value=int(spec["max"]), value=int(default_val), step=1)
                else:
                    form_vals[k] = cols[idx % 3].number_input(spec["label"], min_value=float(spec["min"]), max_value=float(spec["max"]), value=float(default_val), step=float(spec["step"]))

        b1, b2 = st.columns(2)
        save_only = b1.form_submit_button("Save Profile", width="stretch")
        save_and_predict = b2.form_submit_button("Save & Run Prediction", type="primary", width="stretch")

    if save_only or save_and_predict:
        clean, errors = validate_profile({k: str(v) for k, v in form_vals.items()}, Config.DEPARTMENTS, Config.GENDERS)
        if errors:
            for msg in errors.values():
                st.error(msg)
        else:
            with _db_ctx():
                user = db.session.get(User, user_id)
                prof = _get_or_create_profile(user)
                user.name = clean.pop("name")
                for k, v in clean.items():
                    setattr(prof, k, v)
                db.session.commit()
                if save_and_predict and prof.is_ready_for_prediction() and predict.is_ready():
                    pred = prediction_service.create_prediction(user, prof)
                    st.session_state["selected_prediction_id"] = pred.id
                    st.session_state["flash"] = ("success", "Profile updated and new prediction saved!")
                    _nav("prediction")
                else:
                    st.session_state["flash"] = ("success", "Profile saved.")
                    _nav("profile")


def _view_run_prediction(user_id):
    st.markdown("## Run Placement Prediction")
    with _db_ctx():
        user = db.session.get(User, user_id)
        prof = _get_or_create_profile(user)
        ready = prof.is_ready_for_prediction()
        if ready and st.button("⚡ Generate New Prediction", type="primary"):
            if not predict.is_ready():
                st.error("No trained model available yet.")
            else:
                pred = prediction_service.create_prediction(user, prof)
                st.session_state["selected_prediction_id"] = pred.id
                st.success("Prediction saved to your history!")
        pred = None
        if st.session_state.get("selected_prediction_id"):
            pred = Prediction.query.filter_by(id=st.session_state["selected_prediction_id"], user_id=user.id).first()
        if pred is None:
            pred = prediction_service.latest_prediction(user.id)
        snap = (
            dict(
                id=pred.id, status=pred.status, probability=pred.probability,
                predicted_placed=pred.predicted_placed, risk_level=pred.risk_level,
                model_name=pred.model_name, created_at=pred.created_at,
                factors=pred.factors, recommendations=pred.recommendations,
            )
            if pred
            else None
        )

    if not ready:
        st.warning("Complete all 15 profile fields before running a prediction.")
        st.button("Complete Profile", key="pred_complete_prof", on_click=_set_route, args=("profile_edit",))
        return

    if snap is None:
        st.info("Click **Generate New Prediction** above to run the ML model on your profile.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Placement Probability", f"{snap['probability']:.1f}%", snap["status"])
    c2.metric("Risk Level", snap["risk_level"])
    c3.metric("Active Model", snap["model_name"])
    st.progress(snap["probability"] / 100.0)

    l_col, r_col = st.columns(2)
    with l_col:
        st.markdown("#### Strengths")
        for f in snap["factors"].get("strengths", []):
            st.success(f"**{f['text']}** (+{f['impact']:.1f} pts vs avg {f['average']})")
    with r_col:
        st.markdown("#### Weaknesses")
        for f in snap["factors"].get("weaknesses", []):
            st.warning(f"**{f['text']}** ({f['impact']:.1f} pts vs avg {f['average']})")


def _view_history(user_id):
    st.markdown("## Prediction History")
    with _db_ctx():
        rows = prediction_service.user_predictions(user_id)
        data = [
            {
                "id": r.id,
                "Date": r.created_at.strftime("%d %b %Y, %I:%M %p"),
                "Status": r.status,
                "Probability": f"{r.probability:.1f}%",
                "Risk": r.risk_level,
                "Model": r.model_name,
                "Profile": prediction_service.input_summary(r.inputs),
            }
            for r in rows
        ]
    if not data:
        st.info("No predictions yet.")
        return
    st.dataframe(pd.DataFrame(data).drop(columns=["id"]), width="stretch", hide_index=True)


def _view_skill_gap(user_id):
    st.markdown("## Skill Gap Analysis")
    with _db_ctx():
        user = db.session.get(User, user_id)
        prof = _get_or_create_profile(user)
        if not prof.is_ready_for_prediction():
            st.warning("Complete your profile first.")
            return
        gap = insights.skill_gap_analysis(prof.as_dict(), prediction_service.get_placed_p75())
    df_gap = pd.DataFrame(gap["skills"])
    st.bar_chart(df_gap.set_index("name")[["current", "target"]])
    st.dataframe(df_gap[["name", "current", "target", "gap", "status"]], width="stretch", hide_index=True)
    if gap["top_gaps"]:
        st.info("Top 3 areas to improve: " + ", ".join(f"{g['name']} (-{g['gap']:g})" for g in gap["top_gaps"]))


def _view_simulator(user_id):
    st.markdown("## What-If Simulator")
    with _db_ctx():
        user = db.session.get(User, user_id)
        prof = _get_or_create_profile(user)
        if not prof.is_ready_for_prediction():
            st.warning("Complete your profile first.")
            return
        features = prof.features()

    sim_keys = ["cgpa", "backlogs", "attendance", "internships", "projects", "certifications",
                "hackathons", "technical_skill", "dsa_skill", "problem_solving", "communication", "aptitude", "interview_skill"]
    changes = {}
    cols = st.columns(3)
    for idx, key in enumerate(sim_keys):
        spec = FEATURE_SPECS[key]
        if spec["kind"] == "int":
            changes[key] = cols[idx % 3].slider(spec["label"], int(spec["min"]), int(spec["max"]), int(features[key]), 1, key=f"sim_{key}")
        else:
            changes[key] = cols[idx % 3].slider(spec["label"], float(spec["min"]), float(spec["max"]), float(features[key]), float(spec["step"]), key=f"sim_{key}")
    res = predict.simulate(features, changes)
    m1, m2, m3 = st.columns(3)
    m1.metric("Current Probability", f"{res['current']['probability']:.1f}%", res["current"]["status"])
    m2.metric("Simulated Probability", f"{res['simulated']['probability']:.1f}%", f"{res['difference']:+.1f} pts")
    m3.metric("Simulated Risk", res["simulated"]["risk_level"])
    if res["changes"]:
        st.dataframe(pd.DataFrame(res["changes"])[["label", "from", "to", "impact"]], width="stretch", hide_index=True)


def _view_career_guide(user_id):
    st.markdown("## Career Guide & Recommendations")
    with _db_ctx():
        user = db.session.get(User, user_id)
        prof = _get_or_create_profile(user)
        if not prof.is_ready_for_prediction():
            st.warning("Complete your profile first.")
            return
        p_dict = prof.as_dict()
        features = prof.features()
        recs = prediction_service.attach_impacts(insights.build_recommendations(p_dict), features)
        roles = insights.career_matches(p_dict, top_n=6)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Career Role Matches")
        for r in roles:
            st.markdown(f"**{r['role']}** — `{r['match']}%`")
            st.progress(r["match"] / 100.0)
            st.caption(r["focus"])
    with c2:
        st.markdown("#### Actionable Recommendations")
        for r in recs:
            imp = f" *(+{r['impact']:.1f} pts estimate)*" if r.get("impact") else ""
            st.markdown(f"**[{r['priority']}] {r['title']}**{imp}\n\n{r['detail']}")


def _view_report(user_id):
    st.markdown("## My Placement Report")
    with _db_ctx():
        user = db.session.get(User, user_id)
        prof = _get_or_create_profile(user)
        pred = None
        if st.session_state.get("selected_prediction_id"):
            pred = Prediction.query.filter_by(id=st.session_state["selected_prediction_id"], user_id=user.id).first()
        if pred is None:
            pred = prediction_service.latest_prediction(user.id)
        if pred is None:
            st.info("Run a prediction first to generate your report.")
            return
        ctx = prediction_service.build_report_context(user, prof, pred)
        pdf_bytes = build_report_pdf(ctx)
        summary = dict(
            name=ctx["student"]["name"], status=pred.status, probability=pred.probability,
            risk=pred.risk_level, model=pred.model_name, date=pred.created_at.strftime("%d %b %Y, %I:%M %p"),
        )
    st.markdown(
        f'<div class="pa-card"><h3>{escape(summary["name"])}</h3>'
        f'<p><b>Status:</b> {summary["status"]} · <b>Probability:</b> {summary["probability"]:.1f}% · '
        f'<b>Risk:</b> {summary["risk"]} · <b>Model:</b> {escape(summary["model"])} · <b>Date:</b> {summary["date"]}</p></div>',
        unsafe_allow_html=True,
    )
    st.download_button("Download PDF Report", data=pdf_bytes, file_name="placement_report.pdf", mime="application/pdf", type="primary")


def _view_chatbot(user_id):
    st.markdown("## AI Career Assistant")
    if not is_configured():
        st.info("Set `GEMINI_API_KEY` in `.env` or Streamlit Cloud Secrets (or enter a session key below).")
        key_in = st.text_input("Optional Gemini API Key (session only)", type="password", key="chat_key_in")
        if key_in.strip():
            os.environ["GEMINI_API_KEY"] = key_in.strip()

    cols = st.columns(len(chatbot_service.SUGGESTED_QUESTIONS))
    picked = None
    for idx, q in enumerate(chatbot_service.SUGGESTED_QUESTIONS):
        if cols[idx].button(q, key=f"chat_sugg_{idx}", width="stretch"):
            picked = q

    for m in st.session_state["chat_history"]:
        with st.chat_message(m["role"]):
            st.write(m["content"])

    typed = st.chat_input("Ask about your placement estimate, study plan, DSA or interviews...")
    prompt = picked or typed
    if prompt:
        st.session_state["chat_history"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    with _db_ctx():
                        user = db.session.get(User, user_id)
                        prof = _get_or_create_profile(user)
                        reply = chatbot_service.answer(
                            user, prof, prompt, st.session_state["chat_history"][-chatbot_service.MAX_HISTORY_MESSAGES:]
                        )
                    st.write(reply)
                    st.session_state["chat_history"].append({"role": "assistant", "content": reply})
                except AIClientError as exc:
                    st.error(str(exc))


# ------------------------------------------------------------------ Shared EDA & Admin Views
def _view_eda():
    st.markdown("## Exploratory Data Analysis (EDA)")
    with _db_ctx():
        ds = training_service.active_dataset()
        if ds is None:
            st.warning("No dataset registered.")
            return
        ds_name, ds_path = ds.name, ds.abs_path
    try:
        eda = compute_eda_cached(ds_path, load_clean_dataset)
    except (DatasetError, OSError) as exc:
        st.error(f"Could not analyse dataset: {exc}")
        return
    s = eda["summary"]
    st.caption(f"Dataset: **{ds_name}**")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Rows", s["rows"])
    k2.metric("Placed Rate", f"{s['placed_rate']:.1f}%")
    k3.metric("Avg CGPA (Placed)", f"{s['avg_cgpa_placed']:.2f}")
    k4.metric("Avg CGPA (Not Placed)", f"{s['avg_cgpa_not_placed']:.2f}")
    c1, c2 = st.columns(2)
    c1.markdown("#### CGPA Distribution")
    c1.bar_chart(pd.DataFrame({"Placed": eda["cgpa"]["placed"], "Not Placed": eda["cgpa"]["not_placed"]}, index=eda["cgpa"]["labels"]))
    c2.markdown("#### Feature Correlation with Placement")
    c2.bar_chart(pd.DataFrame({"Correlation": eda["target_corr"]["values"]}, index=eda["target_corr"]["labels"]))


def _view_admin_dashboard():
    st.markdown("## Administrator Dashboard")
    with _db_ctx():
        students = User.query.filter_by(role="student").all()
        preds = Prediction.query.order_by(Prediction.created_at.desc()).all()
        evals = training_service.latest_run_rows()
        active_ds = training_service.active_dataset()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Students", len(students))
        c2.metric("Predictions", len(preds))
        c3.metric("Active Dataset", active_ds.name if active_ds else "-")
        active_m = next((e.model_name for e in evals if e.is_active), "-")
        c4.metric("Active Model", active_m)
        recent = [
            {"Student": db.session.get(User, p.user_id).name if db.session.get(User, p.user_id) else "-",
             "Status": p.status, "Probability": f"{p.probability:.1f}%", "Model": p.model_name,
             "Date": p.created_at.strftime("%d %b %Y")}
            for p in preds[:10]
        ]
    if recent:
        st.markdown("#### Recent Predictions")
        st.dataframe(pd.DataFrame(recent), width="stretch", hide_index=True)


def _view_admin_students():
    st.markdown("## Students")
    q = st.text_input("Search by name or email", key="admin_stu_search").strip().lower()
    with _db_ctx():
        users = User.query.filter_by(role="student").order_by(User.created_at.desc()).all()
        rows = []
        for u in users:
            if q and q not in (u.name + " " + u.email).lower():
                continue
            prof = u.profile
            rows.append({
                "Name": u.name, "Email": u.email,
                "Department": prof.department if prof and prof.department else "-",
                "CGPA": f"{prof.cgpa:.2f}" if prof and prof.cgpa is not None else "-",
                "Completion": f"{prof.completion_percent()}%" if prof else "0%",
            })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _view_admin_predictions():
    st.markdown("## All Predictions")
    with _db_ctx():
        preds = Prediction.query.order_by(Prediction.created_at.desc()).all()
        users = {u.id: u for u in User.query.all()}
        rows = [
            {
                "Student": users[p.user_id].name if p.user_id in users else "-",
                "Status": p.status, "Probability": f"{p.probability:.1f}%",
                "Risk": p.risk_level, "Model": p.model_name,
                "Date": p.created_at.strftime("%d %b %Y, %I:%M %p"),
            }
            for p in preds
        ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _view_admin_datasets():
    st.markdown("## Datasets & Training")
    if paths.DEFAULT_DATASET.exists():
        sample = pd.read_csv(paths.DEFAULT_DATASET).head(5).to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV Template", data=sample, file_name="placement_dataset_template.csv", mime="text/csv")

    uploaded = st.file_uploader("Upload CSV Dataset", type=["csv"])
    if uploaded is not None:
        dest = paths.UPLOAD_DIR / "admin_uploaded.csv"
        dest.write_bytes(uploaded.getvalue())
        try:
            raw_df = read_csv_safely(dest)
            rep = validate_dataframe(raw_df)
        except DatasetError as exc:
            st.error(str(exc))
            return
        if not rep["valid"]:
            for err in rep["errors"]:
                st.error(err)
        else:
            st.success(f"Validated {rep['n_rows']} rows.")
            if st.button("Register & Train Models", type="primary"):
                with _db_ctx():
                    ds = Dataset(
                        name=uploaded.name, original_filename=uploaded.name,
                        stored_path=dest.relative_to(paths.BASE_DIR).as_posix(),
                        n_rows=rep["n_rows"], n_cols=rep["n_cols"],
                        n_missing=rep["n_missing_cells"], n_duplicates=rep["n_duplicates"],
                    )
                    db.session.add(ds)
                    db.session.commit()
                    training_service.train_on_dataset(ds)
                st.success("Trained all models on uploaded dataset!")
                st.rerun()

    with _db_ctx():
        all_ds = Dataset.query.order_by(Dataset.uploaded_at.desc()).all()
        rows = [{"Name": d.name, "Rows": d.n_rows, "Status": d.status, "Active": "✅" if d.is_active else ""} for d in all_ds]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _view_admin_models():
    st.markdown("## Models & Evaluation Metrics")
    with _db_ctx():
        evals = training_service.latest_run_rows()
        if not evals:
            st.warning("No model evaluations recorded.")
            return
        rows = [
            {
                "Model": e.model_name, "Active": "✅" if e.is_active else "",
                "Accuracy": f"{e.accuracy:.1%}", "Precision": f"{e.precision:.1%}",
                "Recall": f"{e.recall:.1%}", "F1": f"{e.f1:.1%}",
                "ROC-AUC": f"{e.roc_auc:.1%}", "CV F1": f"{e.cv_f1_mean:.1%}",
            }
            for e in evals
        ]
        names = [e.model_name for e in evals]
        active = next((e.model_name for e in evals if e.is_active), names[0])
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    chosen = st.selectbox("Switch Active Model", names, index=names.index(active))
    if st.button("Activate Selected Model", type="primary"):
        with _db_ctx():
            training_service.activate_model(chosen)
        st.success(f"Activated {chosen}.")
        st.rerun()


# ------------------------------------------------------------------ Main
def main():
    _sync_secrets_to_env()
    _init_session()

    user_info = None
    if st.session_state["user_id"] is not None:
        with _db_ctx():
            u = db.session.get(User, st.session_state["user_id"])
            if u and u.is_active:
                user_info = {"id": u.id, "name": u.name, "is_admin": u.is_admin}
            else:
                st.session_state["user_id"] = None

    _inject_css(logged_in=user_info is not None)

    if user_info is None:
        route = st.session_state["route"]
        if route == "login":
            _render_login(admin_mode=False)
        elif route == "admin_login":
            _render_login(admin_mode=True)
        elif route == "register":
            _render_register()
        else:
            _render_landing()
        return

    if st.session_state["route"] in ("landing", "login", "admin_login", "register"):
        st.session_state["route"] = "admin_dashboard" if user_info["is_admin"] else "dashboard"

    _render_shell_sidebar(user_info)

    route = st.session_state["route"]
    titles = {
        "dashboard": "Dashboard", "profile": "My Profile", "profile_edit": "Edit Profile",
        "prediction": "Run Prediction", "history": "Prediction History",
        "skill_gap": "Skill Gap Analysis", "simulator": "What-If Simulator",
        "career_guide": "Career Guide", "eda": "EDA Insights", "report": "My Report",
        "chatbot": "AI Career Assistant", "admin_dashboard": "Admin Dashboard",
        "admin_students": "Students", "admin_predictions": "Predictions",
        "admin_datasets": "Datasets", "admin_models": "Models & Metrics",
    }
    _render_topbar(titles.get(route, "Dashboard"), user_info)

    uid = user_info["id"]
    if user_info["is_admin"]:
        if route == "admin_students":
            _view_admin_students()
        elif route == "admin_predictions":
            _view_admin_predictions()
        elif route == "admin_datasets":
            _view_admin_datasets()
        elif route == "admin_models":
            _view_admin_models()
        elif route == "eda":
            _view_eda()
        else:
            _view_admin_dashboard()
    else:
        if route == "profile":
            _view_profile(uid, edit_mode=False)
        elif route == "profile_edit":
            _view_profile(uid, edit_mode=True)
        elif route == "prediction":
            _view_run_prediction(uid)
        elif route == "history":
            _view_history(uid)
        elif route == "skill_gap":
            _view_skill_gap(uid)
        elif route == "simulator":
            _view_simulator(uid)
        elif route == "career_guide":
            _view_career_guide(uid)
        elif route == "eda":
            _view_eda()
        elif route == "report":
            _view_report(uid)
        elif route == "chatbot":
            _view_chatbot(uid)
        else:
            _view_student_dashboard(uid)


if __name__ == "__main__":
    main()
