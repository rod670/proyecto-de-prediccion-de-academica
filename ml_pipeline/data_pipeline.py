import os
import numpy as np
import pandas as pd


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
        
        # Probabilidad de reprobar (para evitar fronteras triviales y simular realidad)
        # Target: 1 = En riesgo (reprobado), 0 = Aprobado
        score_riesgo = (
            (20 - promedio) * 0.45 +
            (100 - asistencia) * 0.35 +
            (10 - trabajos) * 2.0
        )
        # Sigmoide con sesgo para desbalance realista (~25% reprobados)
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
    df = add_engineered_features(df)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[OK] Datos generados con Feature Engineering: {df.shape[0]} registros en '{output_path}'")
    return df

if __name__ == "__main__":
    generate_and_clean_data()