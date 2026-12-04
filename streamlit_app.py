"""
PlacementAI - Streamlit entrypoint for Streamlit Community Cloud and local runs.

Run locally:
    streamlit run streamlit_app.py
"""
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import os

import pandas as pd
import streamlit as st

import config  # noqa: F401 - loads .env via python-dotenv on startup
from config import Config
from ml import paths, predict
from ml.eda import compute_eda_cached
from ml.features import EXTRA_PROFILE_SPECS, FEATURE_SPECS, FEATURES, TARGET, format_value
from ml.insights import (
    build_recommendations,
    career_matches,
    profile_strength,
    skill_gap_analysis,
    skill_score,
    strength_label,
)
from ml.preprocess import DatasetError, load_clean_dataset, read_csv_safely, validate_dataframe
from ml.train import set_active_model, train_from_csv
from services.bootstrap import DEMO_STUDENT_NOW
from services.chatbot_service import MAX_HISTORY_MESSAGES, SUGGESTED_QUESTIONS, SYSTEM_PROMPT_HEADER
from utils.ai_client import AIClientError, ask_ai, is_configured
from utils.report_pdf import build_report_pdf

st.set_page_config(
    page_title="PlacementAI — Student Placement Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _sync_secrets_to_env():
    """Forward Streamlit Cloud secrets (e.g. GEMINI_API_KEY) into os.environ when present."""
    try:
        for key in ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_API_URL", "GEMINI_TIMEOUT", "GEMINI_MAX_OUTPUT_TOKENS"):
            if key not in os.environ and key in st.secrets:
                os.environ[key] = str(st.secrets[key])
    except Exception:
        pass


@st.cache_resource(show_spinner="Training ML models on first startup...")
def _ensure_model_ready():
    paths.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    paths.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    if not predict.artifacts_are_current():
        train_from_csv(paths.DEFAULT_DATASET, dataset_name="Synthetic demo dataset")
    return True


PRESETS = {
    "Demo Student": {
        **DEMO_STUDENT_NOW,
        "name": "Demo Student",
        "email": "student@demo.com",
    },
    "Strong Candidate": {
        **DEMO_STUDENT_NOW,
        "name": "Aarav Sharma",
        "email": "aarav@student.edu",
        "cgpa": 8.75,
        "tenth_percentage": 89.0,
        "twelfth_percentage": 87.5,
        "backlogs": 0,
        "attendance": 91.0,
        "internships": 2,
        "projects": 5,
        "certifications": 3,
        "hackathons": 2,
        "programming_rating": 9,
        "technical_skill": 9,
        "communication": 8,
        "aptitude": 8,
        "dsa_skill": 8,
        "problem_solving": 9,
        "interview_skill": 8,
        "programming_skills": "Python, C++, SQL, React, Docker",
        "work_experience_months": 6,
    },
    "Developing Profile": {
        **DEMO_STUDENT_NOW,
        "name": "Rohan Gupta",
        "email": "rohan@student.edu",
        "cgpa": 6.2,
        "tenth_percentage": 68.0,
        "twelfth_percentage": 64.0,
        "backlogs": 2,
        "attendance": 71.0,
        "internships": 0,
        "projects": 1,
        "certifications": 0,
        "hackathons": 0,
        "programming_rating": 4,
        "technical_skill": 4,
        "communication": 4,
        "aptitude": 5,
        "dsa_skill": 3,
        "problem_solving": 4,
        "interview_skill": 4,
        "programming_skills": "C, Python",
        "work_experience_months": 0,
    },
}


def _init_session():
    if "profile" not in st.session_state:
        st.session_state["profile"] = dict(PRESETS["Demo Student"])
    for key, val in st.session_state["profile"].items():
        widget_key = f"inp_{key}"
        if widget_key not in st.session_state:
            st.session_state[widget_key] = val
    if "active_dataset_path" not in st.session_state:
        st.session_state["active_dataset_path"] = str(paths.DEFAULT_DATASET)
    if "active_dataset_name" not in st.session_state:
        st.session_state["active_dataset_name"] = "Synthetic demo dataset"
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []


def _apply_preset(name):
    preset = PRESETS[name]
    st.session_state["profile"] = dict(preset)
    for key, val in preset.items():
        st.session_state[f"inp_{key}"] = val


def _input_groups(features):
    groups = {}
    for key in FEATURES:
        spec = FEATURE_SPECS[key]
        groups.setdefault(spec["group"], []).append(
            {"label": spec["label"], "value": format_value(key, features[key])}
        )
    return groups


def _enrich_recommendations(features, recs):
    targets = {r["feature"]: r["target"] for r in recs if r.get("feature") and r.get("target") is not None}
    gains = predict.probability_gains(features, targets) if targets else {}
    enriched = []
    for r in recs:
        item = dict(r)
        feat = item.get("feature")
        if feat and feat in gains and gains[feat] > 0:
            item["impact"] = gains[feat]
        enriched.append(item)
    return enriched


def _render_sidebar():
    prof = st.session_state["profile"]
    st.sidebar.title("🎓 PlacementAI")
    st.sidebar.caption("Student Profile & Model Inputs")

    preset_cols = st.sidebar.columns(3)
    for idx, label in enumerate(("Demo Student", "Strong Candidate", "Developing Profile")):
        short = ("Demo", "Strong", "Needs Work")[idx]
        if preset_cols[idx].button(short, width="stretch", help=f"Load '{label}' sample values"):
            _apply_preset(label)
            st.rerun()

    with st.sidebar.expander("Student Info (for Report & AI Chat)", expanded=False):
        prof["name"] = st.text_input("Name", key="inp_name")
        prof["email"] = st.text_input("Email", key="inp_email")
        prof["department"] = st.selectbox("Department", Config.DEPARTMENTS, key="inp_department")
        prof["graduation_year"] = int(
            st.number_input("Graduation Year", min_value=2020, max_value=2035, step=1, key="inp_graduation_year")
        )
        prof["gender"] = st.selectbox("Gender", Config.GENDERS, key="inp_gender")
        prof["phone"] = st.text_input("Phone", key="inp_phone")
        prof["programming_skills"] = st.text_input("Programming Languages / Tools", key="inp_programming_skills")

    for group_name in ("Academic", "Experience", "Skills"):
        with st.sidebar.expander(f"{group_name}", expanded=(group_name == "Academic")):
            for key, spec in FEATURE_SPECS.items():
                if spec["group"] != group_name:
                    continue
                if spec["kind"] == "int":
                    prof[key] = int(
                        st.number_input(
                            spec["label"],
                            min_value=int(spec["min"]),
                            max_value=int(spec["max"]),
                            step=int(spec["step"]),
                            key=f"inp_{key}",
                        )
                    )
                else:
                    prof[key] = float(
                        st.number_input(
                            spec["label"],
                            min_value=float(spec["min"]),
                            max_value=float(spec["max"]),
                            step=float(spec["step"]),
                            format="%.2f" if spec["step"] < 0.1 else "%.1f",
                            key=f"inp_{key}",
                        )
                    )
            if group_name == "Skills":
                spec = EXTRA_PROFILE_SPECS["programming_rating"]
                prof["programming_rating"] = int(
                    st.number_input(
                        spec["label"],
                        min_value=int(spec["min"]),
                        max_value=int(spec["max"]),
                        step=1,
                        key="inp_programming_rating",
                    )
                )

    return {k: prof[k] for k in FEATURES}, prof


def _tab_prediction(features, prof, meta):
    result = predict.predict_with_explanation(features)
    prof_dict = {**features, "programming_rating": prof.get("programming_rating", features["technical_skill"])}
    strength = profile_strength(prof_dict)
    sk_score = skill_score(prof_dict)
    gap = skill_gap_analysis(prof_dict, meta.get("placed_p75") if meta else None)
    recs = _enrich_recommendations(features, build_recommendations(prof_dict))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Placement Probability", f"{result['probability']:.1f}%", result["status"])
    c2.metric("Risk Level", result["risk_level"], f"Model: {result['model_name']}")
    c3.metric("Profile Strength", f"{strength:.1f}%", strength_label(strength))
    c4.metric("Skill Score", f"{sk_score:.1f}%", "Avg of 7 skills")

    st.progress(min(max(result["probability"] / 100.0, 0.0), 1.0))

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Top Strengths")
        strengths = result["factors"].get("strengths", [])
        if strengths:
            for item in strengths:
                st.success(f"**{item['text']}** (+{item['impact']:.1f} pts vs dataset avg {item['average']})")
        else:
            st.info("No single feature stands out strongly above average.")

    with col_right:
        st.subheader("Areas Pulling the Estimate Down")
        weaknesses = result["factors"].get("weaknesses", [])
        if weaknesses:
            for item in weaknesses:
                st.warning(f"**{item['text']}** ({item['impact']:.1f} pts vs dataset avg {item['average']})")
        else:
            st.success("No major negative drivers identified.")

    st.divider()
    now = datetime.now()
    pred_obj = SimpleNamespace(
        status=result["status"],
        probability=result["probability"],
        risk_level=result["risk_level"],
        model_name=result["model_name"],
        created_at=now,
    )
    pdf_bytes = build_report_pdf(
        {
            "student": {
                "name": prof.get("name", "Student"),
                "email": prof.get("email", "-"),
                "department": prof.get("department", "-"),
                "graduation_year": prof.get("graduation_year", "-"),
                "phone": prof.get("phone", "-"),
                "gender": prof.get("gender", "-"),
                "programming_skills": prof.get("programming_skills", "-"),
            },
            "prediction": pred_obj,
            "input_groups": _input_groups(features),
            "factors": result["factors"],
            "skill_gap": gap,
            "recommendations": recs,
            "generated_at": now,
        }
    )
    st.download_button(
        "Download Placement Report (PDF)",
        data=pdf_bytes,
        file_name="placement_prediction_report.pdf",
        mime="application/pdf",
        type="primary",
    )
    return result, recs


def _tab_simulator(features):
    st.subheader("What-If Placement Simulator")
    st.caption("Adjust key academic, experience, and skill sliders to see how changes impact your predicted probability.")

    sim_keys = [
        "cgpa", "backlogs", "attendance",
        "internships", "projects", "certifications", "hackathons",
        "technical_skill", "dsa_skill", "problem_solving", "communication", "aptitude", "interview_skill",
    ]
    changes = {}
    cols = st.columns(3)
    for idx, key in enumerate(sim_keys):
        spec = FEATURE_SPECS[key]
        with cols[idx % 3]:
            if spec["kind"] == "int":
                changes[key] = st.slider(
                    spec["label"],
                    min_value=int(spec["min"]),
                    max_value=int(spec["max"]),
                    value=int(features[key]),
                    step=1,
                    key=f"sim_{key}",
                )
            else:
                changes[key] = st.slider(
                    spec["label"],
                    min_value=float(spec["min"]),
                    max_value=float(spec["max"]),
                    value=float(features[key]),
                    step=float(spec["step"]),
                    key=f"sim_{key}",
                )

    sim_res = predict.simulate(features, changes)
    m1, m2, m3 = st.columns(3)
    m1.metric("Current Probability", f"{sim_res['current']['probability']:.1f}%", sim_res["current"]["status"])
    m2.metric(
        "Simulated Probability",
        f"{sim_res['simulated']['probability']:.1f}%",
        f"{sim_res['difference']:+.1f} pts",
    )
    m3.metric("Simulated Risk", sim_res["simulated"]["risk_level"], sim_res["simulated"]["status"])

    if sim_res["changes"]:
        df_changes = pd.DataFrame(sim_res["changes"])
        df_changes.columns = ["FeatureKey", "Feature", "From", "To", "Impact (pts)"]
        st.dataframe(df_changes[["Feature", "From", "To", "Impact (pts)"]], width="stretch", hide_index=True)
    else:
        st.info("Move any slider above to simulate changes against your sidebar profile.")


def _tab_skill_gap_and_career(features, prof, meta, recs):
    prof_dict = {**features, "programming_rating": prof.get("programming_rating", features["technical_skill"])}
    gap = skill_gap_analysis(prof_dict, meta.get("placed_p75") if meta else None)

    st.subheader("Skill Gap Analysis (vs 75th Percentile of Placed Students)")
    df_gap = pd.DataFrame(gap["skills"])
    if not df_gap.empty:
        chart_df = df_gap.set_index("name")[["current", "target"]]
        st.bar_chart(chart_df)
        st.dataframe(
            df_gap[["name", "current", "target", "gap", "status"]].rename(
                columns={"name": "Skill", "current": "Current", "target": "Target", "gap": "Gap", "status": "Status"}
            ),
            width="stretch",
            hide_index=True,
        )

    if gap["top_gaps"]:
        st.info("Top 3 areas to improve: " + ", ".join(f"{g['name']} (-{g['gap']:g})" for g in gap["top_gaps"]))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Career Role Fit")
        for role in career_matches(prof_dict, top_n=6):
            st.markdown(f"**{role['role']}** — `{role['match']}% match`")
            st.progress(min(max(role["match"] / 100.0, 0.0), 1.0))
            st.caption(role["focus"])

    with c2:
        st.subheader("Personalised Recommendations")
        for r in recs:
            impact = f" *(model estimate: +{r['impact']:.1f} pts)*" if r.get("impact") else ""
            st.markdown(f"**[{r['priority']}] {r['title']}**{impact}  \n{r['detail']}")


def _tab_eda():
    dataset_path = Path(st.session_state["active_dataset_path"])
    if not dataset_path.exists():
        dataset_path = paths.DEFAULT_DATASET
    st.subheader(f"Exploratory Data Analysis — {st.session_state['active_dataset_name']}")
    try:
        eda = compute_eda_cached(dataset_path, load_clean_dataset)
    except (DatasetError, OSError) as exc:
        st.error(f"Could not analyse dataset: {exc}")
        return

    s = eda["summary"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Records", s["rows"])
    k2.metric("Placement Rate", f"{s['placed_rate']:.1f}%", f"{s['placed']} placed / {s['not_placed']} not")
    k3.metric("Avg CGPA (Placed)", f"{s['avg_cgpa_placed']:.2f}")
    k4.metric("Avg CGPA (Not Placed)", f"{s['avg_cgpa_not_placed']:.2f}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Placement Distribution by CGPA**")
        cgpa_df = pd.DataFrame(
            {"Placed": eda["cgpa"]["placed"], "Not Placed": eda["cgpa"]["not_placed"]},
            index=eda["cgpa"]["labels"],
        )
        st.bar_chart(cgpa_df)
    with c2:
        st.markdown("**Feature Correlation with Placement**")
        corr_df = pd.DataFrame({"Correlation": eda["target_corr"]["values"]}, index=eda["target_corr"]["labels"])
        st.bar_chart(corr_df)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Average Skills: Placed vs Not Placed**")
        sk_df = pd.DataFrame(
            {"Placed": eda["skill_avg"]["placed"], "Not Placed": eda["skill_avg"]["not_placed"]},
            index=eda["skill_avg"]["labels"],
        )
        st.bar_chart(sk_df)
    with c4:
        st.markdown("**Placement Rate (%) by Internships**")
        int_df = pd.DataFrame(
            {"Placement Rate (%)": [v or 0 for v in eda["internships"]["rates"]]},
            index=eda["internships"]["labels"],
        )
        st.bar_chart(int_df)


def _tab_models_and_training():
    meta = predict.get_meta_or_none()
    if meta:
        st.subheader("Model Evaluation & Comparison")
        st.caption(f"Active model: **{meta['active_model']}** — {meta.get('selection_reason', '')}")
        rows = []
        for name, m in meta["models"].items():
            rows.append(
                {
                    "Model": name,
                    "Active": "✅" if name == meta["active_model"] else "",
                    "Accuracy": f"{m['accuracy']:.1%}",
                    "Precision": f"{m['precision']:.1%}",
                    "Recall": f"{m['recall']:.1%}",
                    "F1": f"{m['f1']:.1%}",
                    "ROC-AUC": f"{m['roc_auc']:.1%}",
                    "5-Fold CV F1": f"{m['cv_f1_mean']:.1%}",
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        model_names = list(meta["models"].keys())
        col_sel, col_btn = st.columns([3, 1])
        chosen = col_sel.selectbox("Switch Active Prediction Model", model_names, index=model_names.index(meta["active_model"]))
        if col_btn.button("Activate Model", width="stretch"):
            set_active_model(chosen)
            st.success(f"Switched active model to {chosen}.")
            st.rerun()

    st.divider()
    st.subheader("Train on Custom Dataset (CSV)")
    if paths.DEFAULT_DATASET.exists():
        sample_csv = pd.read_csv(paths.DEFAULT_DATASET).head(5).to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV Template", data=sample_csv, file_name="placement_dataset_template.csv", mime="text/csv")

    uploaded = st.file_uploader("Upload a CSV with the 15 features + `placed` target column", type=["csv"])
    if uploaded is not None:
        dest = paths.UPLOAD_DIR / "uploaded_streamlit_dataset.csv"
        dest.write_bytes(uploaded.getvalue())
        try:
            raw_df = read_csv_safely(dest)
            report = validate_dataframe(raw_df)
        except DatasetError as exc:
            st.error(f"Dataset error: {exc}")
            return
        if not report["valid"]:
            st.error("Validation failed:\n- " + "\n- ".join(report["errors"]))
            return
        st.success(f"Valid CSV: {report['n_rows']} rows, {report['n_cols']} columns.")
        st.dataframe(raw_df.head(10), width="stretch", hide_index=True)
        if st.button("Train Models on Uploaded CSV", type="primary"):
            with st.spinner("Training all 4 models..."):
                train_from_csv(dest, dataset_name=uploaded.name)
            st.session_state["active_dataset_path"] = str(dest)
            st.session_state["active_dataset_name"] = uploaded.name
            st.success("Retrained all models on your uploaded dataset!")
            st.rerun()


def _build_streamlit_system_prompt(prof, result, recs):
    lines = [
        f"Student name: {prof.get('name', 'Student')}",
        f"Department: {prof.get('department', 'N/A')}",
        f"Graduation year: {prof.get('graduation_year', 'N/A')}",
        "\nProfile (current values):",
    ]
    for key in FEATURE_SPECS:
        lines.append(f"- {FEATURE_SPECS[key]['label']}: {format_value(key, prof.get(key))}")
    if prof.get("programming_skills"):
        lines.append(f"- Programming skills: {prof['programming_skills']}")
    lines.append("\nLatest placement prediction:")
    lines.append(f"- Status: {result['status']}")
    lines.append(f"- Probability: {result['probability']:.1f}%")
    lines.append(f"- Risk level: {result['risk_level']}")
    if result["factors"].get("strengths"):
        lines.append("- Strengths: " + "; ".join(f["text"] for f in result["factors"]["strengths"]))
    if result["factors"].get("weaknesses"):
        lines.append("- Weaknesses: " + "; ".join(f["text"] for f in result["factors"]["weaknesses"]))
    if recs:
        lines.append("- System recommendations:")
        for r in recs[:6]:
            lines.append(f"  - [{r['priority']}] {r['title']}: {r['detail']}")
    return SYSTEM_PROMPT_HEADER + "\n--- Student data ---\n" + "\n".join(lines)


def _tab_chatbot(prof, result, recs):
    st.subheader("AI Career Assistant")
    if not is_configured():
        st.info(
            "Add `GEMINI_API_KEY` to `.env`, your environment, or Streamlit Cloud **App Settings → Secrets** "
            "(or paste a key below for this browser session)."
        )
        session_key = st.text_input("Optional Gemini API Key (session only)", type="password", key="user_gemini_key")
        if session_key.strip():
            os.environ["GEMINI_API_KEY"] = session_key.strip()

    q_cols = st.columns(len(SUGGESTED_QUESTIONS))
    chosen_prompt = None
    for idx, question in enumerate(SUGGESTED_QUESTIONS):
        if q_cols[idx].button(question, key=f"sugg_{idx}", width="stretch"):
            chosen_prompt = question

    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    user_prompt = st.chat_input("Ask about your placement prediction, study plan, DSA, or interviews...")
    prompt = chosen_prompt or user_prompt
    if prompt:
        st.session_state["chat_history"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)
        system_prompt = _build_streamlit_system_prompt(prof, result, recs)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    reply = ask_ai(system_prompt, st.session_state["chat_history"][-MAX_HISTORY_MESSAGES:])
                    st.write(reply)
                    st.session_state["chat_history"].append({"role": "assistant", "content": reply})
                except AIClientError as exc:
                    st.error(str(exc))


def main():
    _sync_secrets_to_env()
    _ensure_model_ready()
    _init_session()

    features, prof = _render_sidebar()
    meta = predict.get_meta_or_none()

    st.title("AI-Based Student Placement Prediction & Career Recommendation")
    st.caption(
        "Educational ML estimate trained on a synthetic dataset (`data/placement_data.csv`). "
        "Predictions are estimates, not guarantees of real placement outcomes."
    )

    tabs = st.tabs([
        "Prediction & Report",
        "What-If Simulator",
        "Skill Gap & Career Guide",
        "EDA Insights",
        "Models & Dataset",
        "AI Career Assistant",
    ])
    with tabs[0]:
        result, recs = _tab_prediction(features, prof, meta)
    with tabs[1]:
        _tab_simulator(features)
    with tabs[2]:
        _tab_skill_gap_and_career(features, prof, meta, recs)
    with tabs[3]:
        _tab_eda()
    with tabs[4]:
        _tab_models_and_training()
    with tabs[5]:
        _tab_chatbot(prof, result, recs)


if __name__ == "__main__":
    main()
