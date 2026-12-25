import os
import streamlit as st
import matplotlib.pyplot as plt

from src.models import get_models
from src.config import config
from src.data_handle import data_loader
from src.eda import (data_summary, features_data_types, missing_values,
                     plot_distributions, plot_correlation, target_distribution)
from src.train import plot_model_comparison
from src.pipeline import run_pipeline

# ---------- Page setup (must be the first st. call) ----------
st.set_page_config(page_title="AutoML Pipeline", layout="wide")
st.title("AutoML Pipeline")

# ---------- 1. Upload ----------
uploaded = st.file_uploader("Upload your dataset", type=["csv", "xlsx"])

# Nothing below runs until a file is uploaded
if uploaded is None:
    st.info("Upload a CSV or Excel file to start.")
    st.stop()

# Streamlit gives an in-memory file, but data_loader / run_pipeline need a path,
# so save the upload into an uploads/ folder (basename avoids odd path characters)
os.makedirs("uploads", exist_ok=True)
file_path = os.path.join("uploads", os.path.basename(uploaded.name))
with open(file_path, "wb") as f:
    f.write(uploaded.getbuffer())

# ---------- 2. Preview ----------
df = data_loader(file_path)
st.subheader("Data preview")
st.write(f"{df.shape[0]} rows × {df.shape[1]} columns")
st.dataframe(df.head())

# ---------- 3. Choices ----------
target = st.selectbox("Target column", df.columns)
problem = st.radio("Problem type", config.PROBLEM_TYPES, horizontal=True)

# ---------- 4. Optional EDA (slow on weak machines, so only on request) ----------
if st.checkbox("Show EDA"):
    st.subheader("Data summary")
    st.write(data_summary(df))

    st.subheader("Data types")
    st.write(features_data_types(df).astype(str))

    st.subheader("Missing values")
    st.write(missing_values(df))

    st.subheader("Feature distributions")
    st.pyplot(plot_distributions(df))
    st.pyplot(plot_correlation(df))
    if problem == "classification":
        st.subheader("Target distribution")
        st.pyplot(target_distribution(df, target))
    plt.close("all")  # free the figures' memory


names = list(get_models(problem).keys())
selected = st.multiselect("Models to train", names, default=names, key=f"models_{problem}")

col1, col2 = st.columns(2)
top_n = col1.number_input("Models to tune", min_value=1, max_value=5, value=2)
n_iter = col2.number_input("Random tries per model", min_value=1, max_value=100, value=20)

# ---------- 5. Run the pipeline ----------
# The inputs that define a run; used to tell if a saved result is still valid
run_key = (file_path, target, problem, int(top_n), int(n_iter),tuple(selected))

if st.button("Run pipeline", disabled=not selected):
    with st.spinner("Training, tuning and evaluating... this can take a while"):
        try:
            # session_state survives Streamlit's rerun-on-every-click behaviour
            st.session_state["result"] = run_pipeline(
                file_path, target, problem, int(top_n), int(n_iter),selected
            )
            st.session_state["run_key"] = run_key
        except (FileNotFoundError, ValueError) as e:
            st.error(str(e))           # clear, expected errors
        except Exception as e:
            st.exception(e)            # anything unexpected, with the traceback

# ---------- 6. Results ----------
if "result" in st.session_state:
    if st.session_state["run_key"] != run_key:
        # file or settings changed after the last run
        st.warning("File or settings changed since the last run. Press Run pipeline again.")
    else:
        result = st.session_state["result"]

        st.header("Results")
        st.success(f"Best model: {result['best_model_name']}")

        # One large number per test metric
        metrics = result["test_metrics"]
        cols = st.columns(len(metrics))
        for col, (name, value) in zip(cols, metrics.items()):
            col.metric(name, f"{value:.4f}")

        st.subheader("Tuned vs untuned (validation)")
        st.dataframe(result["comparison_df"])

        st.subheader("All models (validation)")
        st.dataframe(result["results_df"])
        st.pyplot(plot_model_comparison(result["results_df"], problem))
        plt.close("all")

        # Where the model package was saved, plus a download button for the model
        st.write("Model saved in:", result["model_dir"])
        with open(os.path.join(result["model_dir"], "best_model.pkl"), "rb") as f:
            st.download_button("Download best model", f.read(), file_name="best_model.pkl")