
import os
import hashlib
import streamlit as st
import matplotlib.pyplot as plt

from src.models import get_models
from src.config import config
from src.data_handle import data_loader
from src.eda import (
    data_summary,
    features_data_types,
    missing_values,
    plot_distributions,
    plot_correlation,
    target_distribution
)
from src.train import plot_model_comparison
from src.pipeline import run_pipeline


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AutoML Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #F5F6FA;
}

[data-testid="stSidebar"] {
    background-color: #17243A;
}

[data-testid="stSidebar"] * {
    color: #F1F5F9;
}

.main-title {
    font-size: 36px;
    font-weight: 750;
    color: #17243A;
    margin-bottom: 0;
}

.subtitle {
    color: #718096;
    font-size: 15px;
    margin-top: 5px;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    color: #17243A;
    margin-top: 15px;
    margin-bottom: 12px;
}

div[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #E6EAF0;
    padding: 18px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.03);
}

.stButton > button {
    background-color: #7048E8;
    color: white;
    border-radius: 9px;
    border: none;
    padding: 10px 22px;
    font-weight: 600;
    min-height: 45px;
}

.stButton > button:hover {
    background-color: #5B35C5;
    color: white;
    border: none;
}

div[data-testid="stFileUploader"] {
    background-color: #22334D;
    border-radius: 10px;
    padding: 10px;
}

[data-testid="stDataFrame"] {
    border-radius: 10px;
}

hr {
    border-color: #E6EAF0;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("# 🧠 AutoML Studio")
    st.caption("Automated Machine Learning Platform")

    st.divider()

    st.markdown("### 📂 Dataset")

    uploaded = st.file_uploader(
        "Upload your dataset",
        type=["csv", "xlsx"]
    )

    st.divider()

    st.markdown("### ⚙️ Configuration")

    # Settings are enabled after dataset upload.
    if uploaded is not None:

        file_bytes = uploaded.getvalue()
        file_hash = hashlib.sha256(file_bytes).hexdigest()[:12]

        os.makedirs("uploads", exist_ok=True)

        file_path = os.path.join(
            "uploads",
            f"{file_hash}_{os.path.basename(uploaded.name)}"
        )

        with open(file_path, "wb") as f:
            f.write(file_bytes)

        df = data_loader(file_path)

        target = st.selectbox(
            "Target column",
            df.columns
        )

        problem = st.radio(
            "Problem type",
            config.PROBLEM_TYPES,
            horizontal=True
        )

        st.divider()

        names = list(get_models(problem).keys())

        selected = st.multiselect(
            "Select models",
            names,
            default=names,
            key=f"models_{problem}"
        )

        st.divider()

        st.markdown("### 🎯 Hyperparameter Tuning")

        top_n = st.number_input(
            "Number of models to tune",
            min_value=1,
            max_value=5,
            value=2
        )

        n_iter = st.number_input(
            "Random search iterations",
            min_value=1,
            max_value=100,
            value=20
        )

    else:
        st.info("Upload a dataset to configure your experiment.")

    st.divider()

    st.caption("AutoML Studio | Machine Learning Pipeline")


# =====================================================
# 4. MAIN HEADER
# =====================================================

st.markdown(
    '<p class="main-title">AutoML Studio</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Explore data. Train models. Discover the best performance.</p>',
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# 5. EMPTY STATE
# =====================================================

if uploaded is None:

    st.markdown("## Welcome to AutoML Studio 👋")

    st.write(
        "Start your machine learning experiment by uploading "
        "a CSV or Excel dataset."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        with st.container(border=True):
            st.markdown("### 📊")
            st.markdown("**Explore Data**")
            st.caption("Understand your dataset through statistical summaries and visualizations.")

    with col2:
        with st.container(border=True):
            st.markdown("### 🤖")
            st.markdown("**Train Models**")
            st.caption("Compare multiple machine learning algorithms automatically.")

    with col3:
        with st.container(border=True):
            st.markdown("### 🏆")
            st.markdown("**Find the Best Model**")
            st.caption("Tune hyperparameters and evaluate model performance.")

    st.stop()


# =====================================================
# 6. DATASET OVERVIEW
# =====================================================

st.markdown("## 📊 Dataset Overview")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Total Rows", f"{df.shape[0]:,}")

with c2:
    st.metric("Total Features", df.shape[1])

with c3:
    st.metric("Missing Values", f"{df.isnull().sum().sum():,}")

with c4:
    st.metric("Target", str(target))

st.caption(f"📁 Loaded dataset: {uploaded.name}")

# Navigation tabs
overview_tab, eda_tab, training_tab, results_tab = st.tabs([
    "📋 Data Preview",
    "🔍 Exploratory Analysis",
    "⚙️ Training",
    "🏆 Results"
])


# =====================================================
# 7. DATA PREVIEW
# =====================================================

with overview_tab:

    st.markdown("### Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.markdown("### Statistical Summary")

    st.dataframe(
        df.describe(include="all").transpose(),
        use_container_width=True
    )


# =====================================================
# 8. EXPLORATORY DATA ANALYSIS
# =====================================================

with eda_tab:

    st.markdown("### Exploratory Data Analysis")

    st.write("Understand the structure and quality of your dataset.")

    summary_tab, missing_tab, distributions_tab, correlation_tab = st.tabs([
        "Summary",
        "Missing Values",
        "Distributions",
        "Correlation"
    ])

    with summary_tab:

        st.markdown("#### Data Summary")
        st.write(data_summary(df))

        st.markdown("#### Feature Data Types")
        st.dataframe(
            features_data_types(df).astype(str),
            use_container_width=True
        )

    with missing_tab:

        st.markdown("#### Missing Values")
        st.write(missing_values(df))

        missing_count = df.isnull().sum().sum()

        if missing_count == 0:
            st.success("No missing values detected.")
        else:
            st.warning(f"Found {missing_count:,} missing values.")

    with distributions_tab:

        st.markdown("#### Feature Distributions")
        st.pyplot(
            plot_distributions(df),
            use_container_width=True
        )

        if problem == "classification":
            st.markdown("#### Target Distribution")
            st.pyplot(
                target_distribution(df, target),
                use_container_width=True
            )

    with correlation_tab:

        st.markdown("#### Feature Correlation")
        st.pyplot(
            plot_correlation(df),
            use_container_width=True
        )

    plt.close("all")


# =====================================================
# 9. MODEL TRAINING
# =====================================================

run_key = (
    file_hash,
    target,
    problem,
    int(top_n),
    int(n_iter),
    tuple(selected)
)

with training_tab:

    st.markdown("### Experiment Configuration")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Problem Type**")
        st.info(problem.capitalize())

    with col2:
        st.markdown("**Selected Models**")
        st.info(f"{len(selected)} models")

    st.markdown("#### Selected Algorithms")

    if selected:
        model_cols = st.columns(min(len(selected), 3))

        for i, model in enumerate(selected):
            with model_cols[i % len(model_cols)]:
                with st.container(border=True):
                    st.markdown(f"🤖 **{model}**")
    else:
        st.warning("Select at least one model from the sidebar.")

    st.divider()

    st.markdown("### Ready to start?")

    st.write(
        "The pipeline will train, evaluate, and tune your selected models."
    )

    if st.button(
        "🚀 Run AutoML Pipeline",
        disabled=not selected,
        use_container_width=True
    ):

        with st.spinner("Training and evaluating models..."):

            try:

                result = run_pipeline(
                    file_path,
                    target,
                    problem,
                    int(top_n),
                    int(n_iter),
                    selected
                )

                st.session_state["result"] = result
                st.session_state["run_key"] = run_key

                st.success("Experiment completed successfully!")

            except (FileNotFoundError, ValueError) as e:
                st.error(str(e))

            except Exception as e:
                st.exception(e)


# =====================================================
# 10. RESULTS DASHBOARD
# =====================================================

with results_tab:

    st.markdown("### 🏆 Experiment Results")

    if "result" not in st.session_state:

        st.info("Run an experiment to see the results here.")

    elif st.session_state.get("run_key") != run_key:

        st.warning(
            "Your configuration has changed. Run the pipeline again "
            "to generate updated results."
        )

    else:

        result = st.session_state["result"]

        st.success(
            f"Best Model: {result['best_model_name']}"
        )

        # Test metrics
        st.markdown("#### 📈 Test Performance")

        metrics = result["test_metrics"]

        cols = st.columns(len(metrics))

        for col, (name, value) in zip(cols, metrics.items()):

            with col:
                col.metric(
                    name,
                    f"{value:.4f}"
                )

        st.divider()

        # Model comparison
        st.markdown("#### Model Comparison")

        st.dataframe(
            result["results_df"],
            use_container_width=True
        )

        st.markdown("#### Tuned vs Untuned Models")

        st.dataframe(
            result["comparison_df"],
            use_container_width=True
        )

        st.markdown("#### Performance Visualization")

        st.pyplot(
            plot_model_comparison(
                result["results_df"],
                problem
            ),
            use_container_width=True
        )

        plt.close("all")

        st.divider()

        # Model download
        st.markdown("### 📦 Export Your Model")

        model_path = os.path.join(
            result["model_dir"],
            "best_model.pkl"
        )

        if os.path.exists(model_path):

            with open(model_path, "rb") as f:
                model_bytes = f.read()

            st.download_button(
                "⬇️ Download Best Model",
                data=model_bytes,
                file_name="best_model.pkl",
                mime="application/octet-stream",
                use_container_width=True
            )

        else:
            st.warning("The saved model file was not found.")

        st.caption(
            f"Model location: {result['model_dir']}"
        )
