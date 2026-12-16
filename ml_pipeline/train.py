import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, recall_score, precision_score

def train_model(data_path: str = "data/processed/training_data.csv", model_output: str = "models/model_v1.pkl"):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"No existe el archivo {data_path}. Ejecuta data_pipeline.py primero.")

    df = pd.read_csv(data_path)

    # Features y Target
    features = ["promedio", "asistencia_pct", "trabajos_entregados"]
    target = "en_riesgo"

    X = df[features]
    y = df[target]

    # Split con estratificación para mantener balance de clases
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=6,
        random_state=42,
        class_weight="balanced"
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