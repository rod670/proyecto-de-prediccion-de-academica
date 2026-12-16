# Metodología de Validación y Prevención de Fuga de Datos (*Data Leakage*)

**Proyecto:** Predictor de Rendimiento Académico (Alerta Temprana)  
**Versión del Modelo:** `model_v2` (Random Forest Classifier)  
**Responsable ML:** Rodrigo  

---

## 1. Objetivo de la Validación
Garantizar que el modelo predictivo sea capaz de generalizar patrones reales de riesgo académico en estudiantes nuevos, evitando el sobreajuste (*overfitting*) y asegurando métricas confiables antes de su despliegue en instituciones educativas (colegios y universidades).

---

## 2. Estrategia de Partición de Datos (*Train/Test Split*)

Para evaluar el rendimiento del modelo de manera objetiva sobre datos nunca vistos durante el entrenamiento, se aplicó la siguiente división sobre el dataset procesado ($N = 6,000$ registros):

* **Conjunto de Entrenamiento (*Train Set* - 80% / 4,800 registros):** Utilizado exclusivamente para que el algoritmo `RandomForestClassifier` aprenda las relaciones entre asistencia, entrega de trabajos, promedio parcial y riesgo de reprobación.
* **Conjunto de Prueba (*Test Set* - 20% / 1,200 registros):** Reservado estrictamente para la evaluación final de métricas. El modelo no tiene acceso a estos registros durante la fase de ajuste.
* **Estratificación (`stratify=y`):** Se mantuvo exactamente la misma proporción de clases en ambos subconjuntos ($\approx 78.9\%$ aprobados y $\approx 21.1\%$ en riesgo) para evitar sesgos de muestreo.
* **Reproducibilidad (`random_state=42`):** Fijado para garantizar que cualquier auditoría o reentrenamiento futuro sea completamente reproducible.

---

## 3. Prevención de *Data Leakage* (Fuga de Datos)

El *data leakage* ocurre cuando información del futuro o directamente derivada de la variable objetivo se filtra en las variables de entrada, inflando artificialmente las métricas. Para prevenirlo en este pipeline:

1. **Separación temporal y lógica de variables:** Las variables de entrada (`promedio`, `asistencia_pct`, `trabajos_entregados`) representan indicadores tempranos/parciales del ciclo académico, mientras que la variable objetivo (`en_riesgo`) representa el desenlace final del periodo.
2. **Aislamiento de transformaciones:** Ningún cálculo estadístico o umbral de evaluación del conjunto de prueba influye en la construcción de los árboles del conjunto de entrenamiento.
3. **Eliminación de identificadores:** La columna `estudiante_id` se excluye explícitamente de la matriz de características ($X$) para impedir que el modelo memorice patrones asociados al orden de registro.

---

## 4. Métricas de Evaluación y Resultados (`model_v2`)

Dado que el objetivo principal del sistema es **intervenir a tiempo** antes de que un estudiante repruebe, no basta con medir el acierto global (*Accuracy*); se prioriza el equilibrio entre **Recall** (detectar a la mayor cantidad de alumnos en peligro) y **Precision** (evitar saturar a los tutores con falsas alarmas).

### Resultados obtenidos en el conjunto de prueba ($N = 1,200$):

| Métrica | Valor Obtenido | Interpretación Práctica |
| :--- | :---: | :--- |
| **Accuracy (Exactitud Global)** | **92.00%** | El modelo acierta el estado final en 92 de cada 100 estudiantes evaluados. |
| **Precision (Clase en Riesgo)** | **85.52%** | De cada 100 alertas emitidas por el sistema, ~86 corresponden a estudiantes en riesgo real. |
| **Recall / Sensibilidad (Clase en Riesgo)** | **74.70%** | El sistema logra identificar oportunamente a 3 de cada 4 estudiantes que reprobarían sin intervención. |
| **F1-Score (Clase en Riesgo)** | **0.80** | Balance sólido entre capacidad de detección y confiabilidad de las alertas. |

---

## 5. Validación Futura con Datos Reales de Instituciones (Semanas 3–4)

Al integrar registros históricos reales proporcionados por colegios o universidades:
1. **Validación Temporal Estricta (*Time-Based Split*):** En lugar de una división aleatoria, se entrenará con ciclos académicos pasados (ej. Semestre 2023-I y 2023-II) y se validará exclusivamente con el ciclo más reciente (ej. Semestre 2024-I), replicando exactamente el escenario real de producción.
2. **Monitoreo de *Data Drift*:** Se compararán las distribuciones de notas y asistencia de cada nueva institución contra la línea base antes de emitir predicciones en producción.