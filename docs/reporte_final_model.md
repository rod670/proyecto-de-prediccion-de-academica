# Reporte Final del Modelo Predictivo de Rendimiento Académico

## 1. Resumen Ejecutivo
El prototipo estima una etiqueta de riesgo sintética a partir de indicadores académicos (`promedio`, `asistencia_pct` y `trabajos_entregados`). En la validación temporal sobre las cohortes sintéticas generadas, `model_v3` obtuvo **92.81% de accuracy, 86.61% de precisión, 79.73% de recall y 83.02% de F1**. Estos resultados validan el flujo técnico; no prueban desempeño con estudiantes o resultados académicos reales.

## 2. Evolución del Modelo por Iteración

| Versión | Algoritmo | Registros | Variables | Accuracy | Precision | Recall | F1-Score | Hito Principal |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **v1** | Random Forest (Base) | 2,500 | 3 | 80.20% | 57.22% | 82.40% | 67.54% | Prototipo inicial con datos ruidosos |
| **v2** | Random Forest (Tuned) | 6,000 | 3 | 92.00% | 85.52% | 74.70% | 79.74% | Ajuste de hiperparámetros y escalado |
| **v3 (prototipo)** | **XGBoost + FE** | **8,000 sintéticos** | **6** | **92.81%** | **86.61%** | **79.73%** | **83.02%** | **Búsqueda de hiperparámetros y holdout temporal sintético** |

Los resultados históricos de `v1` y `v2` se calcularon con particiones aleatorias y no son directamente comparables con el holdout temporal de `v3`.

## 3. Factores Determinantes del Riesgo Académico
Gracias a la ingeniería de características (*Feature Engineering*), el modelo pondera el comportamiento integral del alumno:
Las importancias globales del artefacto actual son: `indice_compromiso` (52.4%), `asistencia_pct` (21.9%), `tasa_cumplimiento_tareas` (10.9%), `interaccion_nota_asistencia` (6.8%), `trabajos_entregados` (5.7%) y `promedio` (2.3%). Son importancias del modelo, no efectos causales ni explicaciones individuales.

## 4. Componentes del prototipo
- **Explicabilidad automática:** Cada predicción incluye un diagnóstico en lenguaje natural (ej. *"Promedio crítico, asistencia deficiente"*) para orientar la intervención del tutor.
- **Monitoreo de distribución:** `drift_monitor.py` compara explícitamente un lote nuevo con la referencia; no mide accuracy en producción.
- **Reentrenamiento semanal condicionado:** GitHub Actions procesa `data/incoming/current_data.csv` cuando existe; exige accuracy ≥85% y recall ≥70%, y respalda el modelo anterior.

## 5. Preguntas Frecuentes en Reuniones con Instituciones
- **¿Qué datos necesitan para empezar?** Solo un archivo CSV anonimizado (ID de estudiante, promedio parcial, % de asistencia y entregas) sin nombres ni DNI.
- **¿El modelo ya está validado con una institución?** No. Se requieren datos anonimizados con periodos reales y resultados observados para medir desempeño institucional.
- **¿Cómo evita el sistema dar falsas alarmas?** Se informa precisión y recall en una cohorte temporal sintética; el umbral de calidad también exige recall mínimo durante el reentrenamiento. El resultado debe revalidarse con datos reales.
