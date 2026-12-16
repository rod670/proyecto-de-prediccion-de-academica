# Reporte Final del Modelo Predictivo de Rendimiento Académico

## 1. Resumen Ejecutivo
El sistema de alerta temprana predice el riesgo de reprobación o deserción estudiantil a partir de indicadores académicos y de participación (`promedio`, `asistencia_pct` y `trabajos_entregados`). En su versión productiva (`v3`), el modelo alcanza un **93.38% de exactitud (Accuracy)** y un **87.58% de precisión**, permitiendo identificar oportunamente a más del 80% de los estudiantes en riesgo sin saturar a los tutores con falsas alarmas.

## 2. Evolución del Modelo por Iteración

| Versión | Algoritmo | Registros | Variables | Accuracy | Precision | Recall | F1-Score | Hito Principal |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **v1** | Random Forest (Base) | 2,500 | 3 | 80.20% | 57.22% | 82.40% | 67.54% | Prototipo inicial con datos ruidosos |
| **v2** | Random Forest (Tuned) | 6,000 | 3 | 92.00% | 85.52% | 74.70% | 79.74% | Ajuste de hiperparámetros y escalado |
| **v3 (Prod)** | **Random Forest + FE** | **8,000** | **6** | **93.38%** | **87.58%** | **80.41%** | **83.84%** | **Feature Engineering y comparativa vs. XGBoost** |

## 3. Factores Determinantes del Riesgo Académico
Gracias a la ingeniería de características (*Feature Engineering*), el modelo pondera el comportamiento integral del alumno:
1. **`indice_compromiso` (40.0%):** Combina asistencia y cumplimiento de tareas en un único indicador de hábito académico.
2. **`asistencia_pct` (26.0%):** Principal predictor individual; caídas por debajo del 75% disparan el riesgo de abandono.
3. **`interaccion_nota_asistencia` (16.5%):** Diferencia a los estudiantes que asisten pero tienen dificultades académicas de aquellos que se están desconectando del curso.
4. **`tasa_cumplimiento_tareas` y `trabajos_entregados` (13.7%):** Señal temprana de incumplimiento antes de los exámenes parciales.
5. **`promedio` (3.9%):** Complementa el diagnóstico cuando las notas ya reflejan rezago.

## 4. Arquitectura Lista para Producción
- **Explicabilidad automática:** Cada predicción incluye un diagnóstico en lenguaje natural (ej. *"Promedio crítico, asistencia deficiente"*) para orientar la intervención del tutor.
- **Monitoreo continuo (`drift_monitor.py`):** Detecta cambios bruscos en las escalas de notas o patrones de asistencia mediante Z-score.
- **Reentrenamiento semanal automatizado:** Pipeline ejecutado vía GitHub Actions con compuerta de calidad ($\ge 85\%$ de Accuracy) y respaldo histórico de versiones.

## 5. Preguntas Frecuentes en Reuniones con Instituciones
- **¿Qué datos necesitan para empezar?** Solo un archivo CSV anonimizado (ID de estudiante, promedio parcial, % de asistencia y entregas) sin nombres ni DNI.
- **¿El modelo sirve si nuestra institución tiene criterios propios de evaluación?** Sí. El sistema incluye un módulo de reentrenamiento que calibra el modelo con los datos históricos de cada colegio o universidad en menos de un minuto.
- **¿Cómo evita el sistema dar falsas alarmas?** Mediante las variables compuestas de compromiso e interacción, logrando casi un 88% de precisión en las alertas emitidas.