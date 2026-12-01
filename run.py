import json
from dataclasses import asdict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from grader_contracts.linear_models import ClassificationInput, RegressionInput
from linear_models import (
    _compute_metrics,
    compare_classical_models,
    train_linear_regression,
    train_logistic_classifier,
)


def run_all() -> None:
    # --- 1. Линейная регрессия (Student_Performance.csv) ---
    df_reg = pd.read_csv("Student_Performance.csv")
    df_reg["Extracurricular Activities"] = df_reg["Extracurricular Activities"].map({"Yes": 1, "No": 0})

    X_reg = df_reg.drop(columns=["Performance Index"]).to_numpy(dtype=np.float64)
    y_reg = df_reg["Performance Index"].to_numpy(dtype=np.float64)

    X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

    scaler_r = StandardScaler()
    X_tr_r_scaled = scaler_r.fit_transform(X_tr_r)
    X_te_r_scaled = scaler_r.transform(X_te_r)

    reg_input = RegressionInput(
        train_features=X_tr_r_scaled,
        train_target=y_tr_r,
        test_features=X_te_r_scaled,
        test_target=y_te_r,
        learning_rate=0.05,
        epochs=800,
    )
    reg_res = train_linear_regression(reg_input)
    test_mse = float(mean_squared_error(y_te_r, reg_res.predictions))

    # --- 2. Классификация (german.csv) ---
    # В german.csv разделитель может быть ';' или ',', проверьте файл
    df_clf = pd.read_csv("german.csv", sep=None, engine="python")
    target_col = df_clf.columns[0] # 'Creditability'
    y_clf = df_clf[target_col].to_numpy(dtype=np.int64)
    # Если метки {1, 2}, приводим к {0, 1}; если уже {0, 1} — оставляем как есть
    if set(np.unique(y_clf)) == {1, 2}:
        y_clf = (y_clf == 1).astype(np.int64)

    X_clf = pd.get_dummies(df_clf.drop(columns=[target_col]), drop_first=True).to_numpy(dtype=np.float64)

    X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(
        X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )

    scaler_c = StandardScaler()
    X_tr_c_scaled = scaler_c.fit_transform(X_tr_c)
    X_te_c_scaled = scaler_c.transform(X_te_c)

    clf_input = ClassificationInput(
        train_features=X_tr_c_scaled,
        train_target=y_tr_c,
        test_features=X_te_c_scaled,
        test_target=y_te_c,
        learning_rate=0.1,
        epochs=1000,
    )

    own_clf_res = train_logistic_classifier(clf_input)
    own_metrics = _compute_metrics(y_te_c, own_clf_res.probabilities, own_clf_res.predictions)

    comp_res = compare_classical_models(clf_input)

    # Эталонная sklearn LogisticRegression для полной совместимости с комментарием в докстринге
    sk_lr = LogisticRegression(random_state=42, max_iter=1000)
    sk_lr.fit(X_tr_c_scaled, y_tr_c)
    sk_metrics = _compute_metrics(y_te_c, sk_lr.predict_proba(X_te_c_scaled)[:, 1], sk_lr.predict(X_te_c_scaled))

    results = {
        "linear_regression": {
            "test_mse": round(test_mse, 6),
        },
        "classification": {
            "own_logistic": {k: round(v, 6) for k, v in asdict(own_metrics).items()},
            "logistic_regression": {k: round(v, 6) for k, v in asdict(sk_metrics).items()},
            "decision_tree": {k: round(v, 6) for k, v in asdict(comp_res.decision_tree).items()},
            "knn": {k: round(v, 6) for k, v in asdict(comp_res.knn).items()},
        },
    }

    with open("experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run_all()