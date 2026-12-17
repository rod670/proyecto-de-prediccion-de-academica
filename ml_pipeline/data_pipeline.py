import os
import numpy as np
import pandas as pd


RAW_COLUMNS = ["estudiante_id", "promedio", "asistencia_pct", "trabajos_entregados", "en_riesgo"]


def clean_student_data(df: pd.DataFrame) -> pd.DataFrame:
    """Valida, normaliza y deduplica los datos antes de crear variables derivadas."""
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas obligatorias: {sorted(missing)}")
    cleaned = df.copy()
    for col in RAW_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
    cleaned = cleaned.dropna(subset=RAW_COLUMNS)
    duplicate_keys = ["estudiante_id"]
    if "fecha_corte" in cleaned.columns:
        cleaned["fecha_corte"] = pd.to_datetime(cleaned["fecha_corte"], errors="coerce")
        if cleaned["fecha_corte"].isna().any():
            raise ValueError("fecha_corte contiene fechas vacías o inválidas")
        duplicate_keys.append("fecha_corte")
    cleaned = cleaned.drop_duplicates(subset=duplicate_keys, keep="last")
    invalid = (
        ~cleaned["promedio"].between(0, 20)
        | ~cleaned["asistencia_pct"].between(0, 100)
        | ~cleaned["trabajos_entregados"].between(0, 10)
        | ~cleaned["en_riesgo"].isin([0, 1])
    )
    if invalid.any():
        raise ValueError(f"Hay {int(invalid.sum())} filas con valores fuera de rango.")
    cleaned["estudiante_id"] = cleaned["estudiante_id"].astype(int)
    cleaned["trabajos_entregados"] = cleaned["trabajos_entregados"].astype(int)
    cleaned["en_riesgo"] = cleaned["en_riesgo"].astype(int)
    return cleaned.reset_index(drop=True)


def temporal_train_test_split(
    df: pd.DataFrame, features: list[str], target: str = "en_riesgo",
    time_column: str = "fecha_corte", test_size: float = 0.2,
):
    """Reserva los periodos más recientes para evaluar sin mezclar fechas."""
    missing = (set(features) | {target, time_column}) - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas para la validación temporal: {sorted(missing)}")
    if not 0 < test_size < 1:
        raise ValueError("test_size debe estar entre 0 y 1")
    ordered = df.copy()
    ordered[time_column] = pd.to_datetime(ordered[time_column], errors="coerce")
    if ordered[time_column].isna().any():
        raise ValueError(f"{time_column} contiene fechas vacías o inválidas")
    periods = ordered[time_column].drop_duplicates().sort_values().reset_index(drop=True)
    if len(periods) < 2:
        raise ValueError("Se requieren al menos dos periodos distintos para validar temporalmente")
    cutoff_index = min(max(1, int(np.floor(len(periods) * (1 - test_size)))), len(periods) - 1)
    cutoff = periods.iloc[cutoff_index]
    train = ordered[ordered[time_column] < cutoff].sort_values(time_column)
    test = ordered[ordered[time_column] >= cutoff].sort_values(time_column)
    if train.empty or test.empty or train[target].nunique() < 2 or test[target].nunique() < 2:
        raise ValueError("La partición temporal no contiene ambas clases en entrenamiento y prueba")
    return train[features], test[features], train[target], test[target]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica Feature Engineering tanto para entrenamiento como para inferencia."""
    df = df.copy()
    df["tasa_cumplimiento_tareas"] = (df["trabajos_entregados"] / 10.0).round(2)
    df["indice_compromiso"] = (0.6 * df["asistencia_pct"] + 0.4 * (df["tasa_cumplimiento_tareas"] * 100)).round(2)
    df["interaccion_nota_asistencia"] = ((df["promedio"] / 20.0) * (df["asistencia_pct"] / 100.0)).round(4)
    return df

def generate_and_clean_data(n_students: int = 8000, output_path: str = "data/processed/training_data.csv") -> pd.DataFrame:
    np.random.seed(42)
    data = []

    for sid in range(1, n_students + 1):
        # Asistencia con distribución normal truncada entre 0 y 100
        asistencia = float(np.clip(np.random.normal(78, 16), 10, 100))
        
        # Nota previa / promedio base condicionado pero con ruido
        if asistencia < 65:
            promedio = np.random.normal(9.5, 2.5)
        elif asistencia < 80:
            promedio = np.random.normal(12.0, 2.2)
        else:
            promedio = np.random.normal(14.5, 2.0)
            
        promedio = float(np.clip(promedio, 0, 20))
        
        # Trabajos entregados de 0 a 10
        trabajos = int(np.clip(round(10 * (asistencia / 100) + np.random.normal(0, 1.2)), 0, 10))
        
        # Etiqueta sintética derivada de señales simuladas; no es un resultado académico observado.
        # Target: 1 = En riesgo (simulado), 0 = Sin riesgo (simulado)
        score_riesgo = (
            (20 - promedio) * 0.45 +
            (100 - asistencia) * 0.35 +
            (10 - trabajos) * 2.0
        )
        # El sesgo controla la prevalencia sintética de la clase positiva.
        prob_riesgo = 1 / (1 + np.exp(-(score_riesgo - 24) / 2.2))
        en_riesgo = int(np.random.binomial(1, prob_riesgo))

        data.append({
            "estudiante_id": sid,
            "promedio": round(promedio, 2),
            "asistencia_pct": round(asistencia, 1),
            "trabajos_entregados": trabajos,
            "en_riesgo": en_riesgo
        })

    df = pd.DataFrame(data)
    # Cohortes mensuales simuladas para verificar la partición temporal; no son fechas reales.
    n_periods = min(24, n_students)
    cohort_dates = pd.date_range("2024-01-01", periods=n_periods, freq="MS")
    cohort_size = int(np.ceil(n_students / n_periods))
    df["fecha_corte"] = np.repeat(cohort_dates, cohort_size)[:n_students]
    df = clean_student_data(df)
    df = add_engineered_features(df)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[OK] Datos generados con Feature Engineering: {df.shape[0]} registros en '{output_path}'")
    return df

if __name__ == "__main__":
    generate_and_clean_data()
