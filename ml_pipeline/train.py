import os
import joblib
import pandas as pd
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

    modelos = {
        "RandomForest_v3": RandomForestClassifier(
            n_estimators=250,
            max_depth=8,
            min_samples_split=10,
            random_state=42
        ),
        "XGBoost_v3": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42
        )
    }

    mejor_modelo = None
    mejor_nombre = ""
    mejor_f1 = -1.0

    print("=== Comparación de Modelos (Semana 3 - Feature Engineering) ===\n")

    for nombre, clf in modelos.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        print(f"Modelo: {nombre}")
        print(f"  Accuracy : {acc * 100:.2f}%")
        print(f"  Precision: {prec * 100:.2f}%")
        print(f"  Recall   : {rec * 100:.2f}%")
        print(f"  F1-Score : {f1 * 100:.2f}%\n")

        if f1 > mejor_f1:
            mejor_f1 = f1
            mejor_modelo = clf
            mejor_nombre = nombre

    print(f"--- Ganador seleccionado: {mejor_nombre} ---")
    y_pred_best = mejor_modelo.predict(X_test)
    print(classification_report(y_test, y_pred_best))

    os.makedirs(os.path.dirname(model_output), exist_ok=True)
    joblib.dump(mejor_modelo, model_output)
    print(f"[OK] Modelo productivo guardado en '{model_output}'")


if __name__ == "__main__":
    train_and_compare()
