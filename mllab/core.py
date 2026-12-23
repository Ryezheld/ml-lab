"""Model training with an explicit holdout split and leak-resistant preprocessing."""
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, adjusted_rand_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

ALGORITHMS = [
    "Linear Regression", "Logistic Regression", "Decision Tree", "Random Forest",
    "Gradient Boosting", "K-Nearest Neighbors", "K-Means", "Neural Network", "Large Language Model",
]
QUESTIONS = {
    "Linear Regression": "What numerical value can a straight-line relationship predict?",
    "Logistic Regression": "How likely is this observation to belong to a class?",
    "Decision Tree": "What feature-based questions lead to a prediction?",
    "Random Forest": "Can many randomized trees make a stronger prediction together?",
    "Gradient Boosting": "Can successive models improve earlier predictions?",
    "K-Nearest Neighbors": "What do the most similar examples suggest?",
    "K-Means": "Which groups emerge without knowing the answers beforehand?",
    "Neural Network": "Can learned layers capture more complex patterns?",
    "Large Language Model": "Given previous tokens, what token might come next?",
}

@dataclass
class Result:
    task: str
    model: Any
    metrics: dict
    observed: np.ndarray | None
    predicted: np.ndarray
    labels: list | None
    test_rows: int
    plot_data: pd.DataFrame


def supported_algorithms(task: str) -> list[str]:
    if task == "Regression":
        return ["Linear Regression", "Decision Tree", "Random Forest", "Gradient Boosting", "K-Nearest Neighbors", "Neural Network"]
    if task == "Classification":
        return ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting", "K-Nearest Neighbors", "Neural Network"]
    if task == "Clustering":
        return ["K-Means"]
    raise ValueError("Unknown task")


def create_pipeline(X: pd.DataFrame, estimator):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    if not numeric and not categorical:
        raise ValueError("No usable features found.")
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=25)),
        ]), categorical))
    return Pipeline([("preprocess", ColumnTransformer(transformers)), ("model", estimator)])


def estimator_for(name: str, task: str, n_neighbors: int = 5, clusters: int = 3):
    if name not in supported_algorithms(task):
        raise ValueError(f"{name} does not support {task.lower()} in this lab.")
    if task == "Clustering":
        return KMeans(n_clusters=clusters, random_state=42, n_init=10)
    options = {
        "Linear Regression": LinearRegression,
        "Logistic Regression": lambda: LogisticRegression(max_iter=1000),
        "Decision Tree": lambda: (DecisionTreeRegressor if task == "Regression" else DecisionTreeClassifier)(max_depth=5, random_state=42),
        "Random Forest": lambda: (RandomForestRegressor if task == "Regression" else RandomForestClassifier)(n_estimators=100, random_state=42),
        "Gradient Boosting": lambda: (GradientBoostingRegressor if task == "Regression" else GradientBoostingClassifier)(random_state=42),
        "K-Nearest Neighbors": lambda: (KNeighborsRegressor if task == "Regression" else KNeighborsClassifier)(n_neighbors=n_neighbors),
        "Neural Network": lambda: (MLPRegressor if task == "Regression" else MLPClassifier)(hidden_layer_sizes=(32, 16), max_iter=600, random_state=42, early_stopping=False),
    }
    val = options[name]
    return val() if callable(val) else val


def evaluate(df: pd.DataFrame, task: str, algorithm: str, features: list[str], target: str | None = None,
             n_neighbors: int = 5, clusters: int = 3) -> Result:
    if not features or len(set(features)) != len(features):
        raise ValueError("Choose one or more distinct feature columns.")
    if len(df) < 12:
        raise ValueError("At least 12 rows are needed for this demo.")
    if any(c not in df.columns for c in features):
        raise ValueError("A selected feature is missing.")
    if target and target in features:
        raise ValueError("The target must not also be a feature (target leakage).")
    if len(features) > 30:
        raise ValueError("Select at most 30 feature columns.")
    use_cols = features + ([target] if target else [])
    work = df[use_cols].copy()
    for c in features:
        if work[c].dtype == "object":
            work[c] = work[c].astype("string").fillna("Missing").astype(str)
    if work[features].isna().all(axis=None):
        raise ValueError("All selected feature values are missing.")

    if task == "Clustering":
        if clusters < 2 or clusters >= len(work):
            raise ValueError("Cluster count must be at least 2 and less than the row count.")
        pipe = create_pipeline(work[features], estimator_for(algorithm, task, clusters=clusters))
        labels = pipe.fit_predict(work[features])
        encoded = pipe.named_steps["preprocess"].transform(work[features])
        sizes = np.bincount(labels, minlength=clusters)
        metrics = {"Clusters": clusters, "Smallest cluster": int(sizes.min()), "Largest cluster": int(sizes.max())}
        if len(work) > clusters and len(np.unique(labels)) > 1:
            try:
                metrics["Silhouette (sample)"] = round(float(silhouette_score(encoded, labels, sample_size=min(len(work), 1500), random_state=42)), 3)
            except ValueError:
                pass
        plot_data = work[features].copy()
        plot_data["Cluster"] = pd.Series(labels, index=plot_data.index).astype(str)
        return Result(task, pipe, metrics, None, labels, None, len(work), plot_data)

    if not target or target not in df.columns:
        raise ValueError("Choose a target column for supervised learning.")
    work = work.dropna(subset=[target])
    if len(work) < 12:
        raise ValueError("At least 12 rows with non-missing target values are needed.")
    X = work[features]
    y = work[target]
    if task == "Regression":
        y = pd.to_numeric(y, errors="coerce")
        mask = y.notna()
        X, y = X.loc[mask], y.loc[mask]
        if len(y) < 12:
            raise ValueError("For regression, the target must contain at least 12 numeric values.")
    else:
        if y.nunique() < 2 or y.nunique() > min(25, len(y) // 3):
            raise ValueError("Classification needs 2–25 classes and enough examples per class.")
        y = y.astype(str)
    counts = y.value_counts() if task == "Classification" else None
    stratify = y if task == "Classification" and counts.min() >= 2 and int(np.ceil(len(y)*.25)) >= y.nunique() else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, random_state=42, stratify=stratify)
    if task == "Classification" and ytr.nunique() < y.nunique():
        raise ValueError("Too few examples for some classes. Provide more data.")
    if algorithm == "K-Nearest Neighbors":
        n_neighbors = min(n_neighbors, len(Xtr))
    pipe = create_pipeline(Xtr, estimator_for(algorithm, task, n_neighbors=n_neighbors))
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    if task == "Regression":
        metrics = {
            "Test R²": round(float(r2_score(yte, pred)), 3),
            "Test MAE": round(float(mean_absolute_error(yte, pred)), 3),
            "Test RMSE": round(float(np.sqrt(mean_squared_error(yte, pred))), 3),
        }
        labels = None
    else:
        metrics = {
            "Test accuracy": round(float(accuracy_score(yte, pred)), 3),
            "Test macro F1": round(float(f1_score(yte, pred, average="macro", zero_division=0)), 3),
        }
        labels = sorted(set(yte.astype(str)).union(set(pd.Series(pred).astype(str))))
    plot_data = Xte.copy()
    plot_data["Actual"] = yte.astype(str).values if task == "Classification" else yte.values
    plot_data["Predicted"] = pred
    return Result(task, pipe, metrics, np.asarray(yte), np.asarray(pred), labels, len(Xte), plot_data)
