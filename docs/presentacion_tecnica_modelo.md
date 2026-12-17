# Presentación técnica — Predictor de riesgo académico

Guion de apoyo para una presentación de 5–7 minutos. Los valores mostrados proceden de datos sintéticos.

## Diapositiva 1 — Qué hace el prototipo

**Alerta temprana de riesgo académico**

- Recibe promedio, asistencia y trabajos entregados.
- Devuelve un puntaje y una categoría de riesgo bajo, medio o alto.
- Está pensado para apoyar una revisión humana; no decide intervenciones por sí solo.

**Nota para exponer:** Aclarar desde el inicio que el modelo todavía no ha sido validado con datos de una institución.

## Diapositiva 2 — Cómo fluye la información

`CSV → limpieza y rangos → variables derivadas → entrenamiento temporal → predicción`

- El pipeline valida columnas y rangos, elimina filas incompletas y deduplica por estudiante y periodo cuando hay varias observaciones longitudinales.
- Las variables derivadas combinan cumplimiento de tareas, asistencia e interacción entre nota y asistencia.
- `fecha_corte` se usa para ordenar los periodos y no entra como variable predictora.

**Nota para exponer:** Las fechas del dataset actual son cohortes simuladas. Para una institución deben sustituirse por los periodos reales.

## Diapositiva 3 — Comparación y selección del modelo

- Random Forest y XGBoost se comparan con búsqueda de hiperparámetros.
- La selección se hace por F1 de validación cruzada temporal dentro del entrenamiento.
- El artefacto `model_v3.pkl` corresponde a XGBoost.

**Nota para exponer:** El conjunto temporal reservado se usa al final para reportar métricas, no para escoger parámetros.

## Diapositiva 4 — Resultado de la validación disponible

| Métrica en el holdout sintético | Resultado |
|---|---:|
| Accuracy | 92.81% |
| Precisión | 86.61% |
| Recall de riesgo | 79.73% |
| F1 de riesgo | 83.02% |

- 8.000 filas sintéticas; 6.346 para entrenamiento y 1.654 para prueba.
- El corte temporal separa las cohortes hasta julio de 2025 de las cohortes desde agosto de 2025.

**Nota para exponer:** No comparar directamente estos valores con los resultados históricos de v1/v2, que usaron particiones aleatorias.

## Diapositiva 5 — Qué explica y qué vigila

- El predictor ofrece una explicación en lenguaje natural basada en umbrales y muestra importancias globales del modelo.
- El monitor compara las medias de notas, asistencia y entregas de un lote nuevo con la referencia.
- El reentrenamiento exige accuracy ≥85% y recall ≥70%; antes de sustituir el modelo crea un respaldo.

**Nota para exponer:** Las importancias son globales y no causales. El monitor de drift observa cambios de datos; no mide el desempeño predictivo sin resultados etiquetados.

## Diapositiva 6 — Límites actuales

- Los datos y las etiquetas `en_riesgo` son generados por una fórmula sintética basada en las mismas variables predictoras.
- El holdout temporal comprueba el código con cohortes simuladas, no la generalización a estudiantes reales.
- La explicación individual es heurística; no es una atribución fiel de la decisión de cada árbol.
- El flujo semanal se omite si no hay un lote nuevo en `data/incoming/current_data.csv`.

## Diapositiva 7 — Próximos pasos para un piloto

1. Obtener un CSV anonimizado con periodo real e indicador de resultado observado.
2. Acordar con la institución qué significa riesgo y cuándo queda disponible esa etiqueta.
3. Repetir la validación temporal en ciclos históricos y reportar métricas por cohorte.
4. Conectar el lote nuevo desde un almacenamiento seguro y revisar alertas con el equipo académico.
5. Evaluar calibración y explicaciones por estudiante antes de usar puntajes en decisiones operativas.

## Fuentes internas

- `docs/reporte_final_model.md` — métricas, importancias y límites del artefacto actual.
- `docs/metodolog_a_de_validaci_n_del_modelo_ml.md` — corte temporal y prevención de fuga.
- `docs/data_drift_detection.md` — entrada requerida, monitoreo y compuerta de reentrenamiento.
- `notebooks/validacion_temporal.ipynb` — cálculo reproducible de métricas y predicciones.
