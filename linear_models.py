from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from grader_contracts.linear_models import (
    BaselineComparisonResult,
    ClassificationInput,
    ClassificationMetrics,
    ClassificationResult,
    RegressionInput,
    RegressionResult,
)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> ClassificationMetrics:
    return ClassificationMetrics(
        roc_auc=float(roc_auc_score(y_true, y_prob)),
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
    )


def train_linear_regression(data: RegressionInput) -> RegressionResult:
    """Обучите собственную линейную регрессию на train и верните прогноз для test."""
    X_train = np.asarray(data.train_features, dtype=np.float64)
    y_train = np.asarray(data.train_target, dtype=np.float64).ravel()
    X_test = np.asarray(data.test_features, dtype=np.float64)

    n_samples, n_features = X_train.shape
    weights = np.zeros(n_features, dtype=np.float64)
    bias = 0.0
    loss_history: list[float] = []

    for _ in range(data.epochs):
        preds = X_train @ weights + bias
        errors = preds - y_train

        mse = float(np.mean(errors ** 2))
        loss_history.append(mse)

        grad_w = (2.0 / n_samples) * (X_train.T @ errors)
        grad_b = float((2.0 / n_samples) * np.sum(errors))

        weights -= data.learning_rate * grad_w
        bias -= data.learning_rate * grad_b

    test_predictions = X_test @ weights + bias

    return RegressionResult(
        weights=weights,
        bias=float(bias),
        loss_history=loss_history,
        predictions=test_predictions,
    )


def train_logistic_classifier(data: ClassificationInput) -> ClassificationResult:
    """Обучите собственный логистический классификатор на train и верните прогноз для test."""
    X_train = np.asarray(data.train_features, dtype=np.float64)
    y_train = np.asarray(data.train_target, dtype=np.float64).ravel()
    X_test = np.asarray(data.test_features, dtype=np.float64)

    n_samples, n_features = X_train.shape
    weights = np.zeros(n_features, dtype=np.float64)
    bias = 0.0
    loss_history: list[float] = []
    eps = 1e-12

    for _ in range(data.epochs):
        logits = X_train @ weights + bias
        probs = _sigmoid(logits)

        probs_clipped = np.clip(probs, eps, 1.0 - eps)
        bce = float(-np.mean(y_train * np.log(probs_clipped) + (1.0 - y_train) * np.log(1.0 - probs_clipped)))
        loss_history.append(bce)

        errors = probs - y_train
        grad_w = (1.0 / n_samples) * (X_train.T @ errors)
        grad_b = float((1.0 / n_samples) * np.sum(errors))

        weights -= data.learning_rate * grad_w
        bias -= data.learning_rate * grad_b

    test_probabilities = _sigmoid(X_test @ weights + bias)
    test_predictions = (test_probabilities >= 0.5).astype(int)

    return ClassificationResult(
        weights=weights,
        bias=float(bias),
        loss_history=loss_history,
        probabilities=test_probabilities,
        predictions=test_predictions,
    )


def compare_classical_models(data: ClassificationInput) -> BaselineComparisonResult:
    """Сравните собственную Logistic Regression, Decision Tree и KNN на одном split."""
    X_train = np.asarray(data.train_features, dtype=np.float64)
    y_train = np.asarray(data.train_target, dtype=np.int64).ravel()
    X_test = np.asarray(data.test_features, dtype=np.float64)
    y_test = np.asarray(data.test_target, dtype=np.int64).ravel()

    # 1. Собственная лог. регрессия
    own_res = train_logistic_classifier(data)
    own_metrics = _compute_metrics(y_test, own_res.probabilities, own_res.predictions)

    # 2. Дерево решений
    tree = DecisionTreeClassifier(random_state=42)
    tree.fit(X_train, y_train)
    tree_probs = tree.predict_proba(X_test)[:, 1]
    tree_preds = tree.predict(X_test)
    tree_metrics = _compute_metrics(y_test, tree_probs, tree_preds)

    # 3. Метод k ближайших соседей
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    knn_probs = knn.predict_proba(X_test)[:, 1]
    knn_preds = knn.predict(X_test)
    knn_metrics = _compute_metrics(y_test, knn_probs, knn_preds)

    return BaselineComparisonResult(
        logistic_regression=own_metrics,
        decision_tree=tree_metrics,
        knn=knn_metrics)
