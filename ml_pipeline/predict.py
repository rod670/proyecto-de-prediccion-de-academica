import os
import joblib
import pandas as pd
from typing import Dict, Any, List


class ModelPredictor:
    def __init__(self, model_path: str = "models/model_v2.pkl"):
        # Si aún no existe v2, hace fallback automático a v1
        if not os.path.exists(model_path):
            fallback_path = "models/model_v1.pkl"
            if os.path.exists(fallback_path):
                model_path = fallback_path
            else:
                raise FileNotFoundError(f"No se encontró ningún modelo en {model_path} ni en {fallback_path}")

        self.model = joblib.load(model_path)
        self.features: List[str] = ["promedio", "asistencia_pct", "trabajos_entregados"]

    def get_feature_importances(self) -> Dict[str, float]:
        """Retorna el peso porcentual de cada variable en el modelo."""
        importances = self.model.feature_importances_
        return {
            feat: round(float(imp) * 100, 1)
            for feat, imp in sorted(zip(self.features, importances), key=lambda x: x[1], reverse=True)
        }

    def _generar_explicacion(self, promedio: float, asistencia: float, trabajos: int, risk_score: float) -> str:
        factores = []
        if promedio < 11.0:
            factores.append(f"Promedio crítico ({promedio:.1f}/20)")
        elif promedio < 13.0:
            factores.append(f"Promedio regular/bajo ({promedio:.1f}/20)")

        if asistencia < 70.0:
            factores.append(f"Asistencia deficiente ({asistencia:.1f}%)")
        elif asistencia < 80.0:
            factores.append(f"Asistencia irregular ({asistencia:.1f}%)")

        if trabajos <= 5:
            factores.append(f"Baja entrega de trabajos ({trabajos}/10)")

        if not factores:
            if risk_score >= 35.0:
                return "Factores combinados en zona de observación moderada."
            return "Desempeño general estable sin factores de alarma."

        return "Factores clave: " + ", ".join(factores) + "."

    def predict(self, promedio: float, asistencia_pct: float, trabajos_entregados: int) -> Dict[str, Any]:
        """
        Realiza la predicción y retorna exclusivamente tipos nativos de Python
        para compatibilidad directa con FastAPI / JSON.
        """
        input_data = pd.DataFrame([{
            "promedio": float(promedio),
            "asistencia_pct": float(asistencia_pct),
            "trabajos_entregados": int(trabajos_entregados)
        }])[self.features]

        prob_riesgo = float(self.model.predict_proba(input_data)[0][1])
        risk_score = round(prob_riesgo * 100, 1)

        if risk_score >= 70.0:
            risk_category = "alto"
        elif risk_score >= 35.0:
            risk_category = "medio"
        else:
            risk_category = "bajo"

        explicacion = self._generar_explicacion(
            promedio=promedio,
            asistencia=asistencia_pct,
            trabajos=trabajos_entregados,
            risk_score=risk_score
        )

        return {
            "risk_score": risk_score,
            "risk_category": risk_category,
            "explicacion": explicacion,
            "feature_importance": self.get_feature_importances()
        }


if __name__ == "__main__":
    predictor = ModelPredictor()
    print("Importancia de variables (%):", predictor.get_feature_importances())

    casos = [
        {"nombre": "Alumno en Riesgo", "promedio": 9.5, "asistencia": 65.0, "trabajos": 4},
        {"nombre": "Alumno Medio", "promedio": 12.2, "asistencia": 76.0, "trabajos": 7},
        {"nombre": "Alumno Estable", "promedio": 16.5, "asistencia": 92.0, "trabajos": 10},
    ]

    for c in casos:
        res = predictor.predict(c["promedio"], c["asistencia"], c["trabajos"])
        print(f"\n[{c['nombre']}] -> Riesgo: {res['risk_score']}% ({res['risk_category']})")
        print(f"Detalle: {res['explicacion']}")