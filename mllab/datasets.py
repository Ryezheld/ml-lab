"""Simple reproducible built-in sample datasets and CSV parsing."""
import io
import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs, make_classification, make_regression


def demo_dataset(kind: str, rows: int = 300, noise: float = 20.0) -> pd.DataFrame:
    if kind == "Regression":
        X, y = make_regression(n_samples=rows, n_features=3, n_informative=3, noise=noise, random_state=42)
        return pd.DataFrame({"feature_1": X[:, 0], "feature_2": X[:, 1], "feature_3": X[:, 2], "target_value": y})
    if kind == "Classification":
        X, y = make_classification(n_samples=rows, n_features=4, n_informative=3, n_redundant=0,
                                   n_classes=2, random_state=42, class_sep=1.2)
        result = pd.DataFrame(X, columns=["feature_1", "feature_2", "feature_3", "feature_4"])
        result["class_label"] = pd.Series(y).map({0: "No", 1: "Yes"})
        return result
    if kind == "Clustering":
        X, _ = make_blobs(n_samples=rows, n_features=2, centers=3, cluster_std=1.2, random_state=42)
        return pd.DataFrame(X, columns=["feature_1", "feature_2"])
    raise ValueError("Unknown demo dataset")


def read_csv(upload: bytes, max_bytes: int = 8_000_000) -> pd.DataFrame:
    if not upload:
        raise ValueError("The uploaded CSV is empty.")
    if len(upload) > max_bytes:
        raise ValueError("CSV is too large; use a file under 8 MB for this demo.")
    try:
        df = pd.read_csv(io.BytesIO(upload), sep=None, engine="python", on_bad_lines="error")
    except (UnicodeError, pd.errors.ParserError) as exc:
        raise ValueError("Could not read this CSV. Check encoding and delimiters.") from exc
    if df.empty or df.shape[1] < 2:
        raise ValueError("CSV needs rows and at least two columns.")
    if df.shape[0] > 25000 or df.shape[1] > 80:
        raise ValueError("For a responsive public demo, CSV files are limited to 25,000 rows and 80 columns.")
    df.columns = [str(c).strip() for c in df.columns]
    if not df.columns.is_unique:
        raise ValueError("CSV contains duplicate column names.")
    return df
