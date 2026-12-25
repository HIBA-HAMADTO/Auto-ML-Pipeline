import os
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import config
from src.data_handle import data_loader
from src.eda import (
    data_summary,
    features_data_types,
    missing_values,
    plot_correlation,
    plot_distributions,
    target_distribution,
)
from src.models import get_models
from src.pipeline import run_pipeline
from src.predict import list_saved_models, load_model_package, predict_with_package
from src.train import plot_model_comparison

# ---------- Page setup (must be the first st. call) ----------
st.set_page_config(
    page_title="AutoML Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

THEME_CSS = """
<style>
    :root {
        --bg-black: #0c0a12;
        --surface-dark: #151221;
        --surface-elevated: #1e1930;
        --text-white: #f8f7fc;
        --text-muted: #c4bdd9;
        --purple-primary: #7c3aed;
        --purple-bright: #a855f7;
        --border-purple: rgba(168, 85, 247, 0.35);
    }

    .stApp {
        background: radial-gradient(circle at 15% 0%, rgba(124, 58, 237, 0.18), transparent 42%),
                    var(--bg-black);
        color: var(--text-white);
    }

    .hero-card {
        background: linear-gradient(135deg, #161224 0%, #24173d 60%, #14111f 100%);
        border: 1px solid var(--border-purple);
        border-radius: 18px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
    }

    .hero-badge {
        display: inline-block;
        background: rgba(168, 85, 247, 0.18);
        color: #e9d5ff;
        border: 1px solid rgba(192, 132, 252, 0.45);
        border-radius: 999px;
        padding: 0.2rem 0.75rem;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        margin-bottom: 0.65rem;
    }

    .hero-title {
        color: var(--text-white);
        font-size: 2rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
    }

    .hero-sub {
        color: var(--text-muted);
        margin: 0 0 1rem 0;
        font-size: 0.98rem;
    }

    .step-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
    }

    .step-pill {
        background: var(--bg-black);
        color: var(--text-white);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 10px;
        padding: 0.45rem 0.8rem;
        font-size: 0.84rem;
    }

    .step-pill strong {
        color: #d8b4fe;
    }

    div[data-testid="stMetric"] {
        background: var(--surface-dark);
        border: 1px solid var(--border-purple);
        border-radius: 14px;
        padding: 0.85rem 1rem;
    }

    div[data-testid="stMetric"] label {
        color: var(--text-muted) !important;
    }

    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: var(--text-white) !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background: var(--surface-dark);
        padding: 0.35rem;
        border-radius: 14px;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        color: var(--text-muted);
        padding: 0.55rem 1.1rem;
        font-weight: 600;
    }

    .stTabs [aria-selected="true"] {
        background: var(--purple-primary) !important;
        color: #ffffff !important;
    }

    .stButton > button[kind="primary"],
    .stDownloadButton > button {
        background: linear-gradient(90deg, #7c3aed 0%, #9333ea 100%);
        color: #ffffff;
        border: none;
        border-radius: 10px;
        font-weight: 600;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        filter: brightness(1.08);
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid rgba(168, 85, 247, 0.25);
        border-radius: 12px;
        overflow: hidden;
    }

    /* Sidebar container */
    section[data-testid="stSidebar"] {
        background: #110d1b;
        border-right: 1px solid var(--border-purple);
    }

    section[data-testid="stSidebar"] .stRadio > div {
        gap: 0.45rem;
    }

    /* Turn sidebar radio options into full-width nav buttons */
    section[data-testid="stSidebar"] .stRadio label {
        background: #181326;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 0.7rem 0.9rem;
        width: 100%;
        cursor: pointer;
        transition: all 0.15s ease;
    }

    section[data-testid="stSidebar"] .stRadio label:hover {
        border-color: var(--purple-bright);
        background: #211936;
    }

    section[data-testid="stSidebar"] .stRadio label[data-checked="true"],
    section[data-testid="stSidebar"] .stRadio label:has(input:checked) {
        background: linear-gradient(90deg, #7c3aed 0%, #9333ea 100%);
        border-color: transparent;
        color: #ffffff;
        font-weight: 600;
    }

    /* Hide the default circular radio dot in the sidebar */
    section[data-testid="stSidebar"] .stRadio input[type="radio"] {
        display: none;
    }
    section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label > div:first-child {
        display: none;
    }

    .sidebar-brand {
        font-size: 1.25rem;
        font-weight: 700;
        color: var(--text-white);
        margin-bottom: 0.2rem;
    }
    .sidebar-tag {
        font-size: 0.8rem;
        color: var(--text-muted);
        margin-bottom: 1.2rem;
    }
</style>
"""

st.markdown(THEME_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">AUTO-ML WORKSPACE</div>
        <h1 class="hero-title">AutoML Pipeline Studio</h1>
        <p class="hero-sub">Explore tabular data, benchmark tuned models with MLflow tracking, and score new records from versioned bundles.</p>
        <div class="step-row">
            <div class="step-pill"><strong>01</strong> Upload & Inspect</div>
            <div class="step-pill"><strong>02</strong> Train & Tune</div>
            <div class="step-pill"><strong>03</strong> Predict & Export</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


def _get_numeric_features(preprocessor) -> set:
    """Extract numeric feature names from the fitted ColumnTransformer."""
    num_cols = set()
    if hasattr(preprocessor, "transformers_"):
        for name, _, cols in preprocessor.transformers_:
            if name == "num":
                num_cols.update(cols)
    return num_cols


def _get_feature_defaults(package: dict, feature_names: list[str], num_cols: set) -> dict:
    """Build default values per feature using column mean for numeric features."""
    card = package.get("model_card", {})
    data_info = card.get("data_info", {})
    defaults = {}

    # 1) Optional defaults stored inside model_card.json (if present)
    for source_key in ("feature_defaults", "defaults", "sample_row"):
        candidate = data_info.get(source_key) or card.get(source_key)
        if isinstance(candidate, dict):
            for k, v in candidate.items():
                if v is not None:
                    defaults[k] = v

    # 2) Mean for numeric columns and mode for non-numeric columns from uploaded dataset
    train_path = st.session_state.get("train_file_path")
    if train_path and os.path.exists(train_path):
        try:
            train_df = data_loader(train_path)
            for feat in feature_names:
                if feat in defaults or feat not in train_df.columns:
                    continue
                series = train_df[feat].dropna()
                if series.empty:
                    continue
                if feat in num_cols:
                    numeric_series = pd.to_numeric(series, errors="coerce").dropna()
                    if not numeric_series.empty:
                        defaults[feat] = float(numeric_series.mean())
                else:
                    mode_series = series.mode()
                    if not mode_series.empty:
                        defaults[feat] = str(mode_series.iloc[0])
        except Exception:
            pass

    # 3) Safe fallbacks for any remaining feature
    for feat in feature_names:
        if feat not in defaults:
            defaults[feat] = 0.0 if feat in num_cols else ""

    return defaults


def render_train_tab():
    # ---------- 1. Upload (persisted across sidebar switches) ----------
    uploader_nonce = st.session_state.get("upload_nonce", 0)
    uploaded = st.file_uploader(
        "Upload your dataset (CSV or Excel)",
        type=["csv", "xlsx"],
        key=f"train_upload_{uploader_nonce}",
    )

    if uploaded is not None:
        os.makedirs("uploads", exist_ok=True)
        safe_name = os.path.basename(uploaded.name)
        saved_path = os.path.join("uploads", safe_name)
        with open(saved_path, "wb") as f:
            f.write(uploaded.getbuffer())

        st.session_state["train_file_path"] = saved_path
        st.session_state["train_file_name"] = safe_name

    file_path = st.session_state.get("train_file_path")
    file_name = st.session_state.get("train_file_name")

    if not file_path or not os.path.exists(file_path):
        st.info("Start by dropping a CSV or Excel file above to preview columns and choose your target.")
        return

    col_info, col_clear = st.columns([5, 1])
    with col_info:
        st.caption(f"Active dataset: `{file_name}`")
    with col_clear:
        if st.button("Clear", key="clear_dataset_btn", use_container_width=True):
            for key in (
                "train_file_path",
                "train_file_name",
                "train_target",
                "train_problem",
                "train_top_n",
                "train_n_iter",
                "show_eda",
                "result",
                "run_key",
            ):
                st.session_state.pop(key, None)
            st.session_state["upload_nonce"] = uploader_nonce + 1
            st.rerun()

    # ---------- 2. Preview ----------
    df = data_loader(file_path)
    num_count = len(df.select_dtypes(include="number").columns)
    cat_count = df.shape[1] - num_count

    m1, m2, m3 = st.columns(3)
    m1.metric("Rows", f"{df.shape[0]:,}")
    m2.metric("Numeric Columns", num_count)
    m3.metric("Categorical / Other", cat_count)

    st.subheader("Data Preview")
    st.dataframe(df.head(8), use_container_width=True)

    # ---------- 3. Choices ----------
    c_target, c_prob = st.columns([2, 1])
    with c_target:
        target = st.selectbox("Target column", df.columns, key="train_target")
    with c_prob:
        problem = st.radio("Problem type", config.PROBLEM_TYPES, horizontal=True, key="train_problem")

    # ---------- 4. Optional EDA ----------
    with st.expander("Exploratory Data Analysis (on demand)", expanded=st.session_state.get("show_eda", False)):
        if st.checkbox("Generate EDA charts & summaries", key="show_eda"):
            st.markdown("#### Summary Statistics")
            st.dataframe(data_summary(df), use_container_width=True)

            t_col, m_col = st.columns(2)
            with t_col:
                st.markdown("#### Column Types")
                st.dataframe(features_data_types(df).astype(str), use_container_width=True)
            with m_col:
                st.markdown("#### Missing Values")
                st.dataframe(missing_values(df), use_container_width=True)

            st.markdown("#### Distributions & Correlations")
            st.pyplot(plot_distributions(df), use_container_width=True)
            st.pyplot(plot_correlation(df), use_container_width=True)
            if problem == "classification":
                st.markdown("#### Target Distribution")
                st.pyplot(target_distribution(df, target), use_container_width=True)
            plt.close("all")

    # ---------- 5. Model & Tuning Setup ----------
    names = list(get_models(problem).keys())
    selected = st.multiselect(
        "Models to benchmark",
        names,
        default=names,
        key=f"models_{problem}",
    )

    col1, col2 = st.columns(2)
    top_n = col1.number_input("Top models to tune", min_value=1, max_value=5, value=2, key="train_top_n")
    n_iter = col2.number_input("Random search iterations", min_value=1, max_value=100, value=20, key="train_n_iter")

    run_key = (file_path, target, problem, int(top_n), int(n_iter), tuple(selected))

    if st.button("Run Pipeline", type="primary", disabled=not selected):
        with st.spinner("Training, tuning, evaluating, and packaging the best model..."):
            try:
                st.session_state["result"] = run_pipeline(
                    file_path, target, problem, int(top_n), int(n_iter), selected
                )
                st.session_state["run_key"] = run_key
            except (FileNotFoundError, ValueError) as e:
                st.error(str(e))
            except Exception as e:
                st.exception(e)

    # ---------- 6. Results ----------
    if "result" in st.session_state:
        if st.session_state.get("run_key") != run_key:
            st.warning("Dataset or training settings changed since the last run. Click **Run Pipeline** to refresh.")
        else:
            result = st.session_state["result"]

            st.divider()
            st.subheader("Evaluation Results")
            st.success(f"Best Model: **{result['best_model_name']}**  |  Saved to `{result['model_dir']}`")

            metrics = result["test_metrics"]
            cols = st.columns(len(metrics))
            for col, (name, value) in zip(cols, metrics.items()):
                col.metric(name, f"{value:.4f}")

            tab_comp, tab_all, tab_plot = st.tabs(
                ["Tuned vs. Untuned", "Leaderboard", "Visual Comparison"]
            )
            with tab_comp:
                st.dataframe(result["comparison_df"], use_container_width=True)
            with tab_all:
                st.dataframe(result["results_df"], use_container_width=True)
            with tab_plot:
                st.pyplot(plot_model_comparison(result["results_df"], problem), use_container_width=True)
                plt.close("all")

            model_pkl_path = os.path.join(result["model_dir"], "best_model.pkl")
            if os.path.exists(model_pkl_path):
                with open(model_pkl_path, "rb") as f:
                    st.download_button(
                        "Download best_model.pkl",
                        f.read(),
                        file_name="best_model.pkl",
                        mime="application/octet-stream",
                    )


def render_predict_tab():
    st.subheader("Predict With a Saved Model")

    packages = list_saved_models()
    if not packages:
        st.info("No saved model packages found yet. Run a training job in Train & Evaluate first.")
        return

    selected_pkg = st.selectbox(
        "Choose saved version",
        options=packages,
        format_func=lambda p: p.name,
    )

    try:
        package = load_model_package(selected_pkg)
    except Exception as e:
        st.error(f"Could not load model package: {e}")
        return

    card = package["model_card"]
    feature_names = card.get("data_info", {}).get("feature_names", [])
    num_cols = _get_numeric_features(package["preprocessor"])

    if not feature_names:
        st.warning("No `feature_names` recorded in `model_card.json`.")
        return

    defaults = _get_feature_defaults(package, feature_names, num_cols)

    col_reset, _ = st.columns([1, 5])
    with col_reset:
        if st.button("Reset defaults", key=f"reset_defaults_{selected_pkg.name}", use_container_width=True):
            for feat in feature_names:
                st.session_state.pop(f"feat_{selected_pkg.name}_{feat}", None)
            st.rerun()

    inputs = {}
    cols = st.columns(2)
    for idx, feat in enumerate(feature_names):
        with cols[idx % 2]:
            widget_key = f"feat_{selected_pkg.name}_{feat}"
            default_val = defaults[feat]
            if feat in num_cols:
                try:
                    num_default = float(default_val)
                except (TypeError, ValueError):
                    num_default = 0.0
                inputs[feat] = st.number_input(feat, value=num_default, key=widget_key)
            else:
                text_default = "" if default_val is None else str(default_val)
                inputs[feat] = st.text_input(feat, value=text_default, key=widget_key)

    if st.button("Run Prediction", type="primary"):
        try:
            preds = predict_with_package(inputs, model_dir=selected_pkg)
        except (FileNotFoundError, ValueError, TypeError) as e:
            st.error(str(e))
            return
        except Exception as e:
            st.exception(e)
            return

        st.subheader("Predictions")
        st.dataframe(preds, use_container_width=True)

        st.download_button(
            "Download Predictions (CSV)",
            data=preds.to_csv(index=False).encode("utf-8"),
            file_name=f"predictions_{selected_pkg.name}.csv",
            mime="text/csv",
        )


# ---------- Sidebar Navigation ----------
saved_packages = list_saved_models()

with st.sidebar:
    st.markdown('<div class="sidebar-brand">AutoML Studio</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-tag">Train - Tune - Deploy</div>', unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["Train & Evaluate", "Predict"],
        label_visibility="collapsed",
    )

    st.divider()
    st.metric("Saved Models", len(saved_packages))
    if saved_packages:
        st.caption(f"Latest: `{saved_packages[0].name}`")
    else:
        st.caption("No saved packages yet.")

# ---------- Main Layout ----------
if page == "Train & Evaluate":
    render_train_tab()
else:
    render_predict_tab()