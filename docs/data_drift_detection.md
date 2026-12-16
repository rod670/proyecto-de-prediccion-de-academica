# Detección de Data Drift y Monitoreo en Producción

## 1. Propósito
El monitoreo de *Data Drift* garantiza que el modelo predictivo (`model_v3.pkl`) mantenga su precisión a lo largo del tiempo cuando los colegios e institutos cargan registros de nuevos ciclos académicos. Si las distribuciones de notas, asistencia o entregas cambian bruscamente respecto a los datos de entrenamiento, el sistema emite una alerta temprana antes de degradar las predicciones.

## 2. Variables Monitoreadas y Métrica Utilizada
El módulo `ml_pipeline/drift_monitor.py` evalúa las tres variables base ingresadas por las instituciones:
- `promedio` (escala vigesimal 0–20)
- `asistencia_pct` (porcentaje 0–100%)
- `trabajos_entregados` (conteo 0–10)

Para cada variable se calcula la desviación estandarizada (**Z-score de cambio de media**) comparando el lote actual frente al conjunto de referencia (`data/processed/training_data.csv`):

$$\text{Drift Score} = \frac{|\mu_{\text{actual}} - \mu_{\text{referencia}}|}{\sigma_{\text{referencia}}}$$

## 3. Umbrales y Reglas de Alerta
- **Zona Normal ($\text{Drift Score} \le 0.5$):** Las variaciones corresponden a fluctuaciones naturales entre periodos académicos. El sistema opera sin intervención.
- **Alerta de Desviación ($\text{Drift Score} > 0.5$):** Se activa la bandera `drift_detected: True` y se registra el detalle de la variable afectada. Casos habituales que disparan esta alerta:
  - Cambios en la escala de calificación de una nueva institución (ej. notas sobre 100 en lugar de 20).
  - Cambios estructurales en políticas de asistencia o evaluación remota.

## 4. Protocolo de Respuesta y Reentrenamiento Seguro
1. **Validación de esquema y escala:** Ante una alerta de drift, se verifica que el archivo CSV cargado cumpla con la escala vigesimal (0–20) antes de alimentar el modelo.
2. **Reentrenamiento controlado (`ml_pipeline/retrain.py`):** El pipeline semanal reentrena un modelo candidato con los datos históricos actualizados.
3. **Compuerta de calidad (*Quality Gate*):** El nuevo modelo solo reemplaza a `models/model_v3.pkl` si alcanza un **Accuracy $\ge$ 85%**. De lo contrario, se rechaza el despliegue y se conserva la versión estable anterior (respaldada automáticamente en `models/backups/`).
