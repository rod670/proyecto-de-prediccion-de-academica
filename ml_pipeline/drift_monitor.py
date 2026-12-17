import pandas as pd
from typing import Dict, Any
import argparse


def check_data_drift(
    reference_path: str = "data/processed/training_data.csv",
    current_data: pd.DataFrame = None,
    current_data_path: str = None,
    threshold_std: float = 0.5
) -> Dict[str, Any]:
    """
    Compara las medias de las variables actuales contra la referencia de entrenamiento
    usando desviaciones estándar normalizadas.
    """
    ref_df = pd.read_csv(reference_path)
    if current_data is None:
        if not current_data_path:
            raise ValueError("Pasa current_data o current_data_path con un lote nuevo para monitorear.")
        current_data = pd.read_csv(current_data_path)

    monitored_cols = ["promedio", "asistencia_pct", "trabajos_entregados"]
    missing_ref = set(monitored_cols) - set(ref_df.columns)
    missing_current = set(monitored_cols) - set(current_data.columns)
    if missing_ref or missing_current:
        raise ValueError(f"Faltan columnas monitoreadas: referencia={sorted(missing_ref)}, lote={sorted(missing_current)}")
    if current_data.empty:
        raise ValueError("El lote actual no contiene filas")

    for col, lower, upper in [("promedio", 0, 20), ("asistencia_pct", 0, 100), ("trabajos_entregados", 0, 10)]:
        current_data[col] = pd.to_numeric(current_data[col], errors="coerce")
        if current_data[col].isna().any() or not current_data[col].between(lower, upper).all():
            raise ValueError(f"'{col}' tiene valores ausentes o fuera de rango ({lower}–{upper})")

    alerts = []
    metrics = {}

    for col in monitored_cols:
        ref_mean = float(ref_df[col].mean())
        ref_std = float(ref_df[col].std()) or 1.0
        curr_mean = float(current_data[col].mean())

        drift_score = round(abs(curr_mean - ref_mean) / ref_std, 3)
        is_drifted = drift_score > threshold_std

        metrics[col] = {
            "ref_mean": round(ref_mean, 2),
            "curr_mean": round(curr_mean, 2),
            "drift_z_score": drift_score,
            "alert": is_drifted
        }
        if is_drifted:
            alerts.append(f"Desviación detectada en '{col}' (media actual: {curr_mean:.2f} vs ref: {ref_mean:.2f})")

    return {
        "drift_detected": len(alerts) > 0,
        "alerts": alerts,
        "details": metrics
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compara un lote nuevo con la referencia de entrenamiento.")
    parser.add_argument("--current", required=True, help="CSV nuevo con variables académicas")
    parser.add_argument("--reference", default="data/processed/training_data.csv")
    args = parser.parse_args()
    report = check_data_drift(reference_path=args.reference, current_data_path=args.current)
    print("=== Reporte de Data Drift ===")
    print(report)
