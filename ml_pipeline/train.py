import os
import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from xgboost import XGBClassifier
from ml_pipeline.data_pipeline import clean_student_data, temporal_train_test_split


def train_and_compare(
    data_path: str = "data/processed/training_data.csv",
    model_output: str = "models/model_v3.pkl"
):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"No existe {data_path}. Ejecuta data_pipeline.py primero.")

    df = clean_student_data(pd.read_csv(data_path))

    features = [
        "promedio",
        "asistencia_pct",
        "trabajos_entregados",
        "tasa_cumplimiento_tareas",
        "indice_compromiso",
        "interaccion_nota_asistencia"
    ]
    target = "en_riesgo"

    X_train, X_test, y_train, y_test = temporal_train_test_split(
        df, features=features, target=target, test_size=0.2
    )

    cv = TimeSeriesSplit(n_splits=3)
    candidates = {
        "RandomForest_v3": (
            RandomForestClassifier(min_samples_split=10, random_state=42),
            {"n_estimators": [150, 250], "max_depth": [6, 8]},
        ),
        "XGBoost_v3": (
            XGBClassifier(
                learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                eval_metric="logloss", random_state=42, n_jobs=1,
            ),
            {"n_estimators": [100, 200], "max_depth": [3, 4]},
        ),
    }

    mejor_cv_f1 = -1.0
    mejor_modelo = None
    mejor_nombre = ""

    print("=== Búsqueda temporal de hiperparámetros (Semana 3) ===\n")

    for nombre, (base_model, grid) in candidates.items():
        search = GridSearchCV(
            base_model, grid, scoring="f1", cv=cv, n_jobs=1, refit=True
        )
        search.fit(X_train, y_train)
        clf = search.best_estimator_
        y_pred = clf.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        print(f"Modelo: {nombre}; mejores parámetros: {search.best_params_}; F1 CV: {search.best_score_ * 100:.2f}%")
        print(f"  Accuracy : {acc * 100:.2f}%")
        print(f"  Precision: {prec * 100:.2f}%")
        print(f"  Recall   : {rec * 100:.2f}%")
        print(f"  F1-Score : {f1 * 100:.2f}%\n")

        if search.best_score_ > mejor_cv_f1:
            mejor_cv_f1 = float(search.best_score_)
            mejor_modelo = clf
            mejor_nombre = nombre

    print(f"--- Ganador seleccionado por F1 temporal de validación: {mejor_nombre} ---")
    y_pred_best = mejor_modelo.predict(X_test)
    print(classification_report(y_test, y_pred_best))

    os.makedirs(os.path.dirname(model_output), exist_ok=True)
    joblib.dump(mejor_modelo, model_output)
    print(f"[OK] Modelo productivo guardado en '{model_output}'")


if __name__ == "__main__":
    train_and_compare()
