# 🧪 ML Lab — Interactive Machine Learning Playground

A deployable **Python machine-learning demo** designed for recruiters to use. Choose a model, train it on a reproducible sample dataset or bring your own CSV, inspect evaluation metrics, and visualize results.

## Live Demo

🚀 **[Try ML Lab Online](https://ml-lab-jo6zpagjsa93dmpsvay2e8.streamlit.app/)**

Explore machine learning algorithms, generate
sample datasets, upload CSV files, and evaluate
predictions directly in your browser.
No installation required.

## What it demonstrates

- **Real models:** Linear Regression, Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, K-Nearest Neighbors, K-Means, and a basic Neural Network (MLP).
- **Nine learning questions:** An LLM concept card is included, but no LLM model is trained or hosted.
- **Task-aware selection:** Classification, regression, and clustering use different appropriate models.
- **Honest evaluation:** 75/25 train/test split for supervised models; preprocessing fitted on the training set only.
- **Data exploration:** Built-in generated examples or CSV upload, table preview, automatic schema inspection, and download of predictions.
- **Visual explanations:** Actual-vs-predicted scatter, confusion matrix, and cluster plots.

## Run locally (Windows / PowerShell)

Requires Python 3.11+.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address shown in the terminal (usually `http://localhost:8501`). No Docker or WSL required.

## Test

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

## Deploy a demo online

1. Create a **public GitHub repository** named `ml-lab` and push these project files.
2. Visit [Streamlit Community Cloud](https://share.streamlit.io/), sign in using your GitHub account, and choose **Create app**.
3. Select your repo, branch `main`, and entrypoint file `app.py`.
4. Deploy and copy your public `*.streamlit.app` link into the top of this README and your CV.

The included `requirements.txt` allows Streamlit Community Cloud to install the dependencies.

## Project architecture

```text
app.py               # UI, plots, interactive controls
mllab/core.py        # compatible model registry, preprocessing, training, metrics
mllab/datasets.py    # built-in data and CSV validation
 tests/test_core.py   # automated unit/integration smoke tests
```

## Scope and limitations

- This is a **recruiter-friendly web demo**, not yet the always-on-top native Windows widget. A PySide6 front end could reuse `mllab/` later.
- The CSV upload supports up to 8 MB, 25,000 rows, 80 columns for demo safety and responsiveness.
- Date/time fields are treated as categorical unless manually transformed; text fields are not NLP-processed. High-cardinality categorical values are capped to 25 one-hot groups per feature.
- Your dataset needs a meaningful target for supervised learning. Column-type guessing alone cannot identify your intent.
- Accuracy/score is not a guarantee of generalization. Split-based holdout evaluation is illustrative and does not replace cross-validation, leakage checks, or production monitoring.
- Running the app locally keeps processing local. Deploying to cloud means user uploads are processed on the hosted server. Do not upload private data.

## Suggested next improvements

- Add per-algorithm adjustable hyperparameters and guided explanations.
- Add cross-validation and baseline model comparison.
- Add a PySide6 floating-widget client using the shared ML engine.
- Add GitHub Actions running pytest on every push.

## Portfolio summary

> Built ML Lab, an interactive Python machine-learning playground that supports eight classical ML model families, CSV upload, task-aware model selection, leak-resistant preprocessing pipelines, holdout evaluation, and Plotly visualizations. Designed for a public recruiter demo with reproducible tests and a GitHub-to-Streamlit deployment workflow.
