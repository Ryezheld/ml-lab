import pytest
import pandas as pd
from mllab.core import evaluate, supported_algorithms
from mllab.datasets import demo_dataset, read_csv


def test_regression():
    data = demo_dataset('Regression', 120)
    result = evaluate(data, 'Regression', 'Linear Regression', ['feature_1','feature_2','feature_3'], 'target_value')
    assert 'Test R²' in result.metrics
    assert result.test_rows == 30


def test_classification():
    data = demo_dataset('Classification', 120)
    result = evaluate(data, 'Classification', 'Random Forest', ['feature_1','feature_2','feature_3','feature_4'], 'class_label')
    assert 0 <= result.metrics['Test accuracy'] <= 1


def test_clustering():
    data = demo_dataset('Clustering', 120)
    result = evaluate(data, 'Clustering', 'K-Means', ['feature_1','feature_2'], clusters=3)
    assert len(set(result.predicted)) == 3


def test_reject_target_leakage():
    data = demo_dataset('Regression', 120)
    with pytest.raises(ValueError, match='target must not also be a feature'):
        evaluate(data, 'Regression', 'Linear Regression', ['target_value'], 'target_value')


def test_csv_roundtrip():
    data = demo_dataset('Classification', 80)
    got = read_csv(data.to_csv(index=False).encode())
    assert got.shape == data.shape


def test_unsupported_algorithm():
    assert 'Large Language Model' not in supported_algorithms('Classification')
