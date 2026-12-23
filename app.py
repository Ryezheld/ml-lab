"""Public recruiter-friendly ML Lab web demo; run: streamlit run app.py"""
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.exceptions import ConvergenceWarning

from mllab.core import ALGORITHMS, QUESTIONS, evaluate, supported_algorithms
from mllab.datasets import demo_dataset, read_csv

st.set_page_config(page_title="ML Lab | Interactive Machine Learning", page_icon="🧪", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.8rem;max-width:1200px}
[data-testid='stMetric']{background:rgba(125,125,125,.055);border:1px solid rgba(125,125,125,.16);border-radius:12px;padding:12px}
</style>""", unsafe_allow_html=True)
st.title("🧪 ML Lab")
st.caption("Interactive machine-learning playground · real models · bring your own CSV · built with Python")

with st.sidebar:
    st.header("Experiment setup")
    task = st.radio("What do you want to explore?", ["Regression", "Classification", "Clustering"],
                    help="Regression predicts numbers, classification predicts labels, clustering discovers groups.")
    source = st.radio("Data source", ["Built-in sample", "Upload CSV"], horizontal=True)
    if source == "Built-in sample":
        rows = st.slider("Sample rows", 60, 1000, 300, step=20)
        noise = st.slider("Regression noise", 0, 80, 20, step=5) if task == "Regression" else 20
        df = demo_dataset(task, rows=rows, noise=noise)
    else:
        upload = st.file_uploader("Select a CSV (up to 8 MB)", type=["csv"])
        if upload is None:
            st.info("Choose a file to begin. All model fitting happens during the app session.")
            st.stop()
        try:
            df = read_csv(upload.getvalue())
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
    available = supported_algorithms(task)
    chosen = st.selectbox("Algorithm", available)
    other_columns = df.columns.tolist()
    if task != "Clustering":
        default_target = "target_value" if task == "Regression" else "class_label"
        default_target = default_target if default_target in df else other_columns[-1]
        target = st.selectbox("Target (what should be predicted?)", other_columns,
                              index=other_columns.index(default_target))
        candidates = [c for c in other_columns if c != target]
    else:
        target = None
        candidates = other_columns
    defaults = candidates[:min(4, len(candidates))]
    features = st.multiselect("Input features", candidates, default=defaults)
    neighbors = st.slider("Neighbors (K)", 1, 20, 5) if chosen == "K-Nearest Neighbors" else 5
    clusters = st.slider("Number of clusters", 2, 8, 3) if chosen == "K-Means" else 3

st.subheader(f"{chosen}")
st.info(f"**Question:** {QUESTIONS[chosen]}")
with st.expander("What are the other 9 algorithms?", expanded=False):
    for i, name in enumerate(ALGORITHMS, start=1):
        status = " — concept only (not a trained LLM)" if name == "Large Language Model" else ""
        st.markdown(f"**{i}. {name}:** {QUESTIONS[name]}{status}")

left, right, third = st.columns(3)
left.metric("Rows", f"{len(df):,}")
right.metric("Columns", len(df.columns))
third.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
with st.expander("Inspect dataset", expanded=False):
    st.dataframe(df.head(100), use_container_width=True, hide_index=True)
    st.write("Column types")
    st.dataframe(pd.DataFrame({"column": df.columns, "type": df.dtypes.astype(str).values,
                               "missing": df.isna().sum().values}), hide_index=True)

if not features:
    st.warning("Select at least one input feature in the sidebar.")
    st.stop()
if len(df) > 5000:
    st.warning("Large dataset: model training may be slow in the public demo.")
try:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        with st.spinner("Training and evaluating model…"):
            result = evaluate(df, task, chosen, features, target, neighbors, clusters)
except (ValueError, TypeError, MemoryError) as exc:
    st.error(f"Cannot run this experiment: {exc}")
    st.stop()
if caught:
    st.warning("The optimizer reported a convergence warning. The model may benefit from tuning or more iterations.")

st.subheader("Results")
cols = st.columns(len(result.metrics))
for col, (key, value) in zip(cols, result.metrics.items()):
    col.metric(key, value)
if task != "Clustering":
    st.caption(f"Metrics are measured on {result.test_rows} held-out test rows (25% of labeled data). The model is fitted on the remaining 75%.")
else:
    st.caption("Clustering uses no target labels. Silhouette (when available) measures separation within this sample; it does not establish real-world meaning.")

if task == "Regression":
    fig = px.scatter(result.plot_data, x="Actual", y="Predicted", title="Actual vs predicted · test data",
                     opacity=.75)
    a = np.asarray(result.observed, dtype=float)
    b = np.asarray(result.predicted, dtype=float)
    lower, upper = float(min(a.min(), b.min())), float(max(a.max(), b.max()))
    fig.add_scatter(x=[lower, upper], y=[lower, upper], mode="lines", name="Ideal prediction", line=dict(dash="dash"))
    st.plotly_chart(fig, use_container_width=True)
elif task == "Classification":
    from sklearn.metrics import confusion_matrix
    labels = result.labels
    cm = confusion_matrix(result.observed.astype(str), result.predicted.astype(str), labels=labels)
    fig = px.imshow(cm, x=labels, y=labels, text_auto=True, title="Confusion matrix · test data",
                    labels={"x": "Predicted", "y": "Actual", "color": "Count"}, aspect="auto")
    st.plotly_chart(fig, use_container_width=True)
else:
    numeric = result.plot_data[features].select_dtypes(include="number").columns.tolist()
    if len(numeric) >= 2:
        fig = px.scatter(result.plot_data, x=numeric[0], y=numeric[1], color="Cluster",
                         title="Clusters · first two numeric features")
    elif len(numeric) == 1:
        fig = px.histogram(result.plot_data, x=numeric[0], color="Cluster", title="Clusters by selected numeric feature")
    else:
        fig = px.histogram(result.plot_data, x="Cluster", title="Cluster sizes")
    st.plotly_chart(fig, use_container_width=True)

with st.expander("View and download predictions", expanded=False):
    st.dataframe(result.plot_data.head(250), use_container_width=True, hide_index=True)
    st.download_button("Download results as CSV", data=result.plot_data.to_csv(index=False).encode("utf-8"),
                       file_name="ml_lab_results.csv", mime="text/csv")

st.divider()
st.caption("Educational demo, not an automated decision-making system. Upload only non-sensitive, permitted datasets; hosted deployments process data on the server. No permanent storage is implemented by this app.")
st.caption("Built with Streamlit, scikit-learn, pandas and Plotly · Source code and reproducible tests available in the GitHub repository.")
