import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, recall_score, precision_score
from ml_pipeline.data_pipeline import clean_student_data, temporal_train_test_split

def train_model(data_path: str = "data/processed/training_data.csv", model_output: str = "models/model_v2.pkl"):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"No existe el archivo {data_path}. Ejecuta data_pipeline.py primero.")

    df = clean_student_data(pd.read_csv(data_path))

    # Features y Target
    features = ["promedio", "asistencia_pct", "trabajos_entregados"]
    target = "en_riesgo"

    X_train, X_test, y_train, y_test = temporal_train_test_split(
        df, features=features, target=target, test_size=0.2
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_split=10,
        random_state=42,
    )
    clf.fit(X_train, y_train)

    # Evaluación
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)

    print("--- Métricas de Validación ---")
    print(f"Accuracy : {acc * 100:.2f}%")
    print(f"Precision: {prec * 100:.2f}%")
    print(f"Recall   : {rec * 100:.2f}%")
    print("\nReporte detallado:\n", classification_report(y_test, y_pred))

    os.makedirs(os.path.dirname(model_output), exist_ok=True)
    joblib.dump(clf, model_output)
    print(f"[OK] Modelo guardado en '{model_output}'")

if __name__ == "__main__":
    train_model()
