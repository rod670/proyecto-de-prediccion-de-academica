# Detección de Data Drift y Monitoreo en Producción

## 1. Propósito
El monitor compara un lote nuevo con una referencia y reporta cambios en las medias de notas, asistencia y entregas. Esto mide cambio de distribución; no mide la accuracy del modelo ni sustituye la evaluación con etiquetas reales.

## 2. Variables Monitoreadas y Métrica Utilizada
El módulo `ml_pipeline/drift_monitor.py` evalúa las tres variables base ingresadas por las instituciones:
- `promedio` (escala vigesimal 0–20)
- `asistencia_pct` (porcentaje 0–100%)
- `trabajos_entregados` (conteo 0–10)

El lote actual se proporciona explícitamente con `--current data/incoming/current_data.csv`; no se genera una muestra aleatoria de la referencia. El CSV debe contener las tres variables monitoreadas dentro de sus rangos admitidos. La referencia predeterminada es `data/processed/training_data.csv`:

$$\text{Drift Score} = \frac{|\mu_{\text{actual}} - \mu_{\text{referencia}}|}{\sigma_{\text{referencia}}}$$

## 3. Umbrales y Reglas de Alerta
- **Sin alerta ($\text{Drift Score} \le 0.5$):** El lote no superó el umbral configurado.
- **Alerta de desviación ($\text{Drift Score} > 0.5$):** Se activa `drift_detected: True` y se informa qué variable superó el umbral. Esto es un indicador para revisar, no una declaración automática de degradación del modelo.
  - Cambios en la escala de calificación de una nueva institución (ej. notas sobre 100 en lugar de 20).
  - Cambios estructurales en políticas de asistencia o evaluación remota.

## 4. Protocolo de Respuesta y Reentrenamiento Seguro
1. **Entrada nueva:** `data/incoming/current_data.csv` queda excluido de Git para no versionar registros estudiantiles. Para reentrenar debe incluir además `estudiante_id`, `en_riesgo` y `fecha_corte`.
2. **Ejecución semanal:** GitHub Actions omite monitoreo y entrenamiento cuando no hay un lote nuevo. Cuando existe, ejecuta el monitor y entrena solo con ese archivo.
3. **Validación temporal:** El candidato se evalúa con los periodos más recientes del lote; no se mezclan fechas entre entrenamiento y prueba.
4. **Compuerta de calidad:** El modelo reemplaza a `models/model_v3.pkl` solo si accuracy es al menos 85% y recall de la clase en riesgo es al menos 70%. Si no cumple, se rechaza y se conserva el modelo actual; antes de reemplazarlo se crea un respaldo.

La referencia del repositorio es sintética. Para medir desempeño institucional se necesita un lote etiquetado con resultados observados; sin etiquetas, el monitor solo puede describir drift.
