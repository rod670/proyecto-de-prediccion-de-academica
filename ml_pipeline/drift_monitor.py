import pandas as pd
from typing import Dict, Any


def check_data_drift(
    reference_path: str = "data/processed/training_data.csv",
    current_data: pd.DataFrame = None,
    threshold_std: float = 0.5
) -> Dict[str, Any]:
    """
    Compara las medias de las variables actuales contra la referencia de entrenamiento
    usando desviaciones estándar normalizadas.
    """
    ref_df = pd.read_csv(reference_path)
    if current_data is None:
        current_data = ref_df.sample(frac=0.2, random_state=99)

    monitored_cols = ["promedio", "asistencia_pct", "trabajos_entregados"]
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
    report = check_data_drift()
    print("=== Reporte de Data Drift ===")
    print(report)