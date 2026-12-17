# Metodología de Validación y Prevención de Fuga de Datos (*Data Leakage*)

**Proyecto:** Predictor de Rendimiento Académico (Alerta Temprana)  
**Versión del Modelo:** `model_v2` (Random Forest Classifier)  
**Responsable ML:** Rodrigo  

---

## 1. Objetivo de la Validación
Garantizar que el modelo predictivo sea capaz de generalizar patrones reales de riesgo académico en estudiantes nuevos, evitando el sobreajuste (*overfitting*) y asegurando métricas confiables antes de su despliegue en instituciones educativas (colegios y universidades).

---

## 2. Estrategia de Partición de Datos (*Train/Test Split*)

El entrenamiento usa una división cronológica implementada en `temporal_train_test_split`: ordena por `fecha_corte`, conserva los periodos más antiguos para entrenamiento y reserva el 20% más reciente para prueba. Una fecha nunca aparece en ambos grupos. El script falla si faltan fechas válidas o si la partición no contiene ambas clases. Para datos institucionales, `fecha_corte` debe ser la fecha real de observación o el periodo académico; las fechas secuenciales creadas por el generador solo permiten verificar el flujo técnico con datos simulados.

* **Entrenamiento:** usa solo observaciones anteriores al corte temporal.
* **Prueba:** usa solo los periodos posteriores al corte, sin estratificación aleatoria.
* **Reproducibilidad:** el orden temporal y los parámetros del modelo son deterministas.

---

## 3. Prevención de *Data Leakage* (Fuga de Datos)

El *data leakage* ocurre cuando información del futuro o directamente derivada de la variable objetivo se filtra en las variables de entrada, inflando artificialmente las métricas. Para prevenirlo en este pipeline:

1. **Separación temporal y lógica de variables:** `fecha_corte` se usa solo para ordenar y separar; no se entrega al clasificador. Las variables de entrada (`promedio`, `asistencia_pct`, `trabajos_entregados`) representan indicadores tempranos/parciales y `en_riesgo` es la etiqueta.
2. **Aislamiento de transformaciones:** Ningún cálculo estadístico o umbral de evaluación del conjunto de prueba influye en la construcción de los árboles del conjunto de entrenamiento.
3. **Eliminación de identificadores:** La columna `estudiante_id` se excluye explícitamente de la matriz de características ($X$) para impedir que el modelo memorice patrones asociados al orden de registro.

---

## 4. Métricas de Evaluación y Resultados (`model_v2`)

Dado que el objetivo principal del sistema es **intervenir a tiempo** antes de que un estudiante repruebe, no basta con medir el acierto global (*Accuracy*); se prioriza el equilibrio entre **Recall** (detectar a la mayor cantidad de alumnos en peligro) y **Precision** (evitar saturar a los tutores con falsas alarmas).

### Métricas históricas de `model_v2`

Los siguientes valores pertenecen a una partición aleatoria anterior y se conservan como referencia histórica. No son el resultado de la nueva validación temporal y no deben interpretarse como evidencia de generalización a una institución real.

| Métrica | Valor Obtenido | Interpretación Práctica |
| :--- | :---: | :--- |
| **Accuracy (Exactitud Global)** | **92.00%** | El modelo acierta el estado final en 92 de cada 100 estudiantes evaluados. |
| **Precision (Clase en Riesgo)** | **85.52%** | De cada 100 alertas emitidas por el sistema, ~86 corresponden a estudiantes en riesgo real. |
| **Recall / Sensibilidad (Clase en Riesgo)** | **74.70%** | El sistema logra identificar oportunamente a 3 de cada 4 estudiantes que reprobarían sin intervención. |
| **F1-Score (Clase en Riesgo)** | **0.80** | Balance sólido entre capacidad de detección y confiabilidad de las alertas. |

---

## 5. Alcance de los datos

El generador actual crea datos y etiquetas sintéticas; `en_riesgo` se muestrea a partir de una fórmula que depende de las mismas variables de entrada. Por ello, las métricas sirven para comprobar el pipeline, pero no sustituyen una evaluación con resultados reales. Para validar en una institución se necesitan registros anonimizados con periodo y resultado observado, una vez que ese resultado sea conocido.
