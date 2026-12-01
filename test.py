import numpy as np
import pytest

from grader_contracts.linear_models import ClassificationInput, RegressionInput
from linear_models import (
    compare_classical_models,
    train_linear_regression,
    train_logistic_classifier,
)


def test_linear_regression_convergence():
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(200, 2))
    y_train = 3.0 * X_train[:, 0] - 2.0 * X_train[:, 1] + 5.0
    X_test = rng.normal(size=(40, 2))
    y_test = 3.0 * X_test[:, 0] - 2.0 * X_test[:, 1] + 5.0

    res = train_linear_regression(
        RegressionInput(
            train_features=X_train,
            train_target=y_train,
            test_features=X_test,
            test_target=y_test,
            learning_rate=0.05,
            epochs=500,
        )
    )

    assert len(res.loss_history) == 500
    assert res.loss_history[-1] < res.loss_history[0]
    assert res.weights == pytest.approx([3.0, -2.0], abs=1e-2)
    assert res.bias == pytest.approx(5.0, abs=1e-2)
    assert res.predictions == pytest.approx(y_test, abs=1e-1)


def test_logistic_classifier_separable():
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(200, 2))
    y_train = (X_train[:, 0] + X_train[:, 1] > 0).astype(int)
    X_test = rng.normal(size=(50, 2))
    y_test = (X_test[:, 0] + X_test[:, 1] > 0).astype(int)

    res = train_logistic_classifier(
        ClassificationInput(
            train_features=X_train,
            train_target=y_train,
            test_features=X_test,
            test_target=y_test,
            learning_rate=0.2,
            epochs=800,
        )
    )

    assert len(res.loss_history) == 800
    assert res.loss_history[-1] < res.loss_history[0]
    assert np.all((res.probabilities >= 0.0) & (res.probabilities <= 1.0))
    assert set(np.unique(res.predictions)).issubset({0, 1})
    assert np.mean(res.predictions == y_test) > 0.9


def test_compare_classical_models():
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(150, 3))
    y_train = (X_train[:, 0] > 0).astype(int)
    X_test = rng.normal(size=(50, 3))
    y_test = (X_test[:, 0] > 0).astype(int)

    comp = compare_classical_models(
        ClassificationInput(
            train_features=X_train,
            train_target=y_train,
            test_features=X_test,
            test_target=y_test,
        )
    )

    for model_metrics in (comp.logistic_regression, comp.decision_tree, comp.knn):
        assert 0.0 <= model_metrics.roc_auc <= 1.0
        assert 0.0 <= model_metrics.accuracy <= 1.0
        assert 0.0 <= model_metrics.precision <= 1.0
        assert 0.0 <= model_metrics.recall <= 1.0
        assert 0.0 <= model_metrics.f1 <= 1.0
