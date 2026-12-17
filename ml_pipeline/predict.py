import os
import joblib
import pandas as pd
from typing import Dict, Any, List


class ModelPredictor:
    def __init__(self, model_path: str = "models/model_v3.pkl"):
        if not os.path.exists(model_path):
            fallback_path = "models/model_v2.pkl"
            if os.path.exists(fallback_path):
                model_path = fallback_path
            else:
                raise FileNotFoundError(f"No se encontró modelo en {model_path} ni en {fallback_path}")

        self.model = joblib.load(model_path)
        default_features = [
            "promedio", "asistencia_pct", "trabajos_entregados",
            "tasa_cumplimiento_tareas", "indice_compromiso", "interaccion_nota_asistencia"
        ]
        self.features: List[str] = list(getattr(self.model, "feature_names_in_", default_features))

    def _preparar_features(self, promedio: float, asistencia_pct: float, trabajos_entregados: int) -> pd.DataFrame:
        tasa_tareas = round(trabajos_entregados / 10.0, 2)
        indice_compromiso = round(0.6 * asistencia_pct + 0.4 * (tasa_tareas * 100), 2)
        interaccion = round((promedio / 20.0) * (asistencia_pct / 100.0), 4)

        return pd.DataFrame([{
            "promedio": float(promedio),
            "asistencia_pct": float(asistencia_pct),
            "trabajos_entregados": int(trabajos_entregados),
            "tasa_cumplimiento_tareas": float(tasa_tareas),
            "indice_compromiso": float(indice_compromiso),
            "interaccion_nota_asistencia": float(interaccion)
        }])[self.features]

    def get_feature_importances(self) -> Dict[str, float]:
        importances = self.model.feature_importances_
        return {
            feat: round(float(imp) * 100, 1)
            for feat, imp in sorted(zip(self.features, importances), key=lambda x: x[1], reverse=True)
        }

    def _generar_explicacion(self, promedio: float, asistencia: float, trabajos: int, risk_score: float) -> str:
        factores = []
        if promedio < 11.5:
            factores.append(f"Promedio crítico ({promedio:.1f}/20)")
        elif promedio < 13.0 and risk_score >= 35.0:
            factores.append(f"Promedio en zona de observación ({promedio:.1f}/20)")

        if asistencia < 70.0:
            factores.append(f"Asistencia deficiente ({asistencia:.1f}%)")
        elif asistencia < 78.0 and risk_score >= 35.0:
            factores.append(f"Asistencia irregular ({asistencia:.1f}%)")

        if trabajos <= 5:
            factores.append(f"Baja entrega de trabajos ({trabajos}/10)")

        if not factores:
            if risk_score >= 35.0:
                return "Factores combinados en zona de observación moderada."
            return "Desempeño general estable sin factores de alarma."

        return "Factores clave: " + ", ".join(factores) + "."

    def predict(self, promedio: float, asistencia_pct: float, trabajos_entregados: int) -> Dict[str, Any]:
        if not 0 <= float(promedio) <= 20:
            raise ValueError("promedio debe estar entre 0 y 20")
        if not 0 <= float(asistencia_pct) <= 100:
            raise ValueError("asistencia_pct debe estar entre 0 y 100")
        if not 0 <= int(trabajos_entregados) <= 10:
            raise ValueError("trabajos_entregados debe estar entre 0 y 10")

        input_data = self._preparar_features(promedio, asistencia_pct, trabajos_entregados)

        class_index = list(self.model.classes_).index(1)
        prob_riesgo = float(self.model.predict_proba(input_data)[0][class_index])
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
