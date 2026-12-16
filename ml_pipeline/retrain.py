import os
import shutil
import joblib
import pandas as pd
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from ml_pipeline.data_pipeline import add_engineered_features


def retrain_production_model(
    new_data_path: str = "data/processed/training_data.csv",
    model_path: str = "models/model_v3.pkl",
    backup_dir: str = "models/backups",
    min_accuracy: float = 0.85
) -> dict:
    if not os.path.exists(new_data_path):
        raise FileNotFoundError(f"No se encontró dataset en {new_data_path}")

    df = pd.read_csv(new_data_path)
    required_cols = {"promedio", "asistencia_pct", "trabajos_entregados", "en_riesgo"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Faltan columnas obligatorias: {required_cols - set(df.columns)}")

    # Aplicar Feature Engineering si viene crudo
    if "indice_compromiso" not in df.columns:
        df = add_engineered_features(df)

    features = [
        "promedio",
        "asistencia_pct",
        "trabajos_entregados",
        "tasa_cumplimiento_tareas",
        "indice_compromiso",
        "interaccion_nota_asistencia"
    ]
    X = df[features]
    y = df["en_riesgo"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidate_model = RandomForestClassifier(
        n_estimators=250,
        max_depth=8,
        min_samples_split=10,
        random_state=42
    )
    candidate_model.fit(X_train, y_train)

    y_pred = candidate_model.predict(X_test)
    new_acc = round(float(accuracy_score(y_test, y_pred)), 4)
    new_f1 = round(float(f1_score(y_test, y_pred)), 4)

    if new_acc < min_accuracy:
        return {
            "status": "rejected",
            "reason": f"Accuracy ({new_acc*100:.2f}%) debajo del umbral mínimo ({min_accuracy*100:.0f}%)",
            "accuracy": new_acc,
            "f1_score": new_f1
        }

    # Respaldar modelo anterior antes de sobrescribir
    if os.path.exists(model_path):
        os.makedirs(backup_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = os.path.join(backup_dir, f"model_backup_{timestamp}.pkl")
        shutil.copy2(model_path, backup_path)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(candidate_model, model_path)

    return {
        "status": "updated",
        "model_path": model_path,
        "records_used": len(df),
        "accuracy": new_acc,
        "f1_score": new_f1
    }


if __name__ == "__main__":
    resultado = retrain_production_model()
    print("Resultado de reentrenamiento:", resultado)