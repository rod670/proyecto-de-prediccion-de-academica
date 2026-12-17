# Mejoras del modelo semana a semana

## Semana 1 — Datos y línea base

- Se añadió limpieza de filas incompletas, deduplicación por `estudiante_id` y `fecha_corte` cuando hay varias observaciones por periodo, y validación de rangos antes del entrenamiento.
- El generador produce datos sintéticos reproducibles. La etiqueta `en_riesgo` también es sintética y se deriva de las variables de entrada.

## Semana 2 — Predicción y validación

- El entrenamiento reserva periodos posteriores mediante `fecha_corte`; no mezcla fechas entre entrenamiento y prueba.
- El predictor adapta las columnas a las que realmente espera el artefacto v1, v2 o v3 y valida los rangos de entrada.
- Los resultados anteriores de v1 y v2 proceden de particiones aleatorias y se conservan solo como referencia histórica.

## Semana 3 — Comparación y ajuste

- Se comparan Random Forest y XGBoost mediante búsqueda de hiperparámetros con validación temporal dentro del conjunto de entrenamiento.
- El modelo se elige por F1 de validación cruzada temporal y se evalúa una sola vez en la cohorte reservada.
- XGBoost fue seleccionado por F1 de validación cruzada temporal. En 8.000 filas sintéticas, el holdout obtuvo 92.81% accuracy, 86.61% precisión, 79.73% recall y 83.02% F1. La evaluación no representa resultados de una institución.

## Semana 4 — Seguimiento y reentrenamiento

- El monitor ahora requiere un lote actual explícito y señala cambios de distribución de las variables base.
- El reentrenamiento usa el lote nuevo, una partición temporal y una compuerta mínima de 85% accuracy y 70% recall.
- GitHub Actions omite el trabajo si no hay un CSV nuevo. Los archivos de entrada están excluidos de Git.

## Semanas 5–6 — Cierre técnico

- Este documento y el reporte final registran las métricas, el criterio de selección y los límites de la evaluación.
- El notebook `validacion_temporal.ipynb` permite inspeccionar el corte temporal, el reporte de métricas, las importancias globales y predicciones de ejemplo.
- La presentación técnica describe el flujo y los pendientes necesarios antes de afirmar validez institucional.

## Pendiente para una evaluación real

Se necesita un lote anonimizado con periodo real y resultado observado (`en_riesgo`). La simulación sirve para comprobar que el código corre de principio a fin; no permite concluir que el modelo prediga reprobación o deserción en estudiantes reales.
