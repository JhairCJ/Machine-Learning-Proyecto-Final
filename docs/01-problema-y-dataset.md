# Problema y conjunto de datos

## Problema

Clasificación binaria de registros médicos a partir de características numéricas.

- **Entrada:** 30 mediciones numéricas por registro (radio, textura, perímetro, área, suavidad,
  compacidad, concavidad, puntos cóncavos, simetría, dimensión fractal — cada una con media, error
  estándar y peor valor).
- **Salida:** probabilidad de que el caso sea **maligno** (clase positiva) o **benigno**.
- **Aplicación:** apoyo al tamizaje; el error costoso es un falso negativo (clasificar como benigno
  un caso maligno), por eso se prioriza el **recall** de la clase positiva.

## Conjunto de datos principal

**Breast Cancer Wisconsin (Diagnostic) Data Set** — UCI Machine Learning Repository.

| Atributo | Valor |
|---|---|
| Muestras | 569 |
| Variables | 30 numéricas continuas |
| Clases | 2 (maligno = 0, benigno = 1) |
| Distribución | 212 malignos / 357 benignos |
| Valores faltantes | Ninguno |
| Acceso | `sklearn.datasets.load_breast_cancer()` |

### Origen y licencia

- Contribuyentes: Dr. William H. Wolberg, W. Nick Street, Olvi L. Mangasarian.
- Fuente original: <https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic>
- Licencia: uso libre con atribución (CC BY 4.0 en UCI).

### Carga

```python
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer(as_frame=True)
X = data.data        # 30 columnas numéricas
y = data.target      # 0 = maligno, 1 = benigno
```

## Conjunto de datos secundario (opcional)

**Heart Disease UCI (Cleveland)** — clasificación binaria de presencia de enfermedad cardíaca.

| Atributo | Valor |
|---|---|
| Muestras | 303 |
| Variables | 13 (mayormente numéricas, algunas categóricas codificadas) |
| Clases | 2 (presencia / ausencia) |
| Valores faltantes | Codificados como `?` — requieren limpieza |
| Descarga | <https://archive.ics.uci.edu/static/public/45/heart+disease.zip> |

Su rol es mostrar que el mismo pipeline generaliza a otro registro médico tabular.

## Limitaciones conocidas

- Muestra pequeña (569): alta varianza en las métricas; conviene validación cruzada complementaria.
- Dataset de un solo centro clínico: posible sesgo de recolección.
- Clases desbalanceadas: el *accuracy* sola puede ser engañoso.
- Las variables ya vienen preprocesadas desde imágenes digitalizadas; no se ejercita extracción de features.
