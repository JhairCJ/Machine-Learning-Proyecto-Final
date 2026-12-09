# Conclusiones y limitaciones

## Conclusiones

- Se implementó un flujo completo y reproducible para clasificar registros médicos
  tabulares con una red neuronal en PyTorch: carga, partición estratificada,
  estandarización, entrenamiento con parada temprana y evaluación.
- Ambas configuraciones del MLP alcanzaron un desempeño alto y un F1 de la clase
  maligno cercano a 0.95.

  | Configuración | Accuracy | Precision | Recall | F1 | ROC-AUC |
  |---|---|---|---|---|---|
  | A — SGD (30→32→2) | 0.9651 | 0.9394 | 0.9688 | 0.9538 | 0.9913 |
  | B — Adam (30→64→32→2) | 0.9651 | 0.9677 | 0.9375 | 0.9524 | 0.9948 |

- La configuración A obtuvo mayor **recall** de la clase maligno; la B obtuvo mayor
  **precision** y ROC-AUC. El compromiso entre recall y precision es el resultado
  más informativo de la comparación.
- La **regresión logística** (modelo base) obtuvo el mejor F1 (0.9841) y ROC-AUC
  (0.9954) del estudio, por encima de ambas redes. En datos tabulares pequeños y con
  fronteras casi lineales, los modelos simples pueden ser competitivos; por eso toda
  evaluación debe incluir una línea base.

## Limitaciones

- El conjunto es pequeño (569 registros) y proviene de un solo centro clínico: las
  métricas tienen alta varianza y podrían no generalizar a otras poblaciones.
- Las variables derivan de imágenes ya procesadas; no se ejercita la extracción de
  características.
- El desbalance de clases hace que el accuracy por sí solo sea engañoso.
- Una sola partición train/val/test no captura la variabilidad del desempeño.

## Trabajo futuro

- Validación cruzada y búsqueda sistemática de hiperparámetros.
- Ponderación de clases y umbral de decisión ajustado al costo del falso negativo.
- Evaluación sobre un segundo conjunto (por ejemplo, Heart Disease UCI) para medir
  generalización.
