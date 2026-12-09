# Plan del Proyecto Final — Clasificación de registros médicos

**Módulo:** Deep Learning · **Modalidad:** grupal (3–5) · **Entrega:** sábado 12/12/2026

---

## 1. Resumen ejecutivo

Clasificación binaria de registros clínicos tabulares (numéricos) usando una red neuronal
*Multilayer Perceptron* (MLP) en PyTorch. Se comparan **al menos dos configuraciones**
(arquitectura y/u optimizador) y se reportan métricas, curvas de entrenamiento y conclusiones.

- **Dataset principal:** Breast Cancer Wisconsin (Diagnostic) — 569 muestras, 30 variables numéricas.
- **Dataset secundario (opcional):** Heart Disease UCI (Cleveland) — para validar que el enfoque generaliza.
- **Criterio de evaluación del docente:** comprensión e implementación correcta, no solo el *accuracy*.

---

## 2. Tema elegido y justificación

**Tema #3 — Clasificación de registros médicos mediante características numéricas.**

¿Por qué?
- Es un problema **tabular** realista: cada fila es un registro clínico con características numéricas.
- El dataset principal es **pequeño, limpio y reproducible** (viene incluido en scikit-learn, sin descargas ni credenciales).
- Permite demostrar el ciclo completo: preprocesamiento → red neuronal → entrenamiento → evaluación → interpretación.
- Deja espacio para **comparar configuraciones** y para **analizar limitaciones** (desbalance, sobreajuste, tamaño de muestra), que es justo lo que valora la consigna.

---

## 3. Problema a resolver

Dado un conjunto de mediciones numéricas extraídas de un registro médico (p. ej. radio, textura,
perímetro, área, suavidad, compacidad, concavidad de un núcleo celular), predecir si el caso es
**maligno** o **benigno**.

- **Entrada:** vector de 30 características numéricas.
- **Salida:** probabilidad de clase (2 clases) → decisión binaria.
- **Tipo de tarea:** clasificación binaria supervisada.
- **Métrica objetivo principal:** F1-score de la clase positiva (maligno), con recall alto por ser el error costoso.

---

## 4. Fuentes de datos

### 4.1 Principal — Breast Cancer Wisconsin (Diagnostic) ✅

| | |
|---|---|
| **Origen** | UCI ML Repository (Wolberg et al.) |
| **Acceso** | `sklearn.datasets.load_breast_cancer()` — **sin descarga** |
| **Tamaño** | 569 muestras · 30 features · 2 clases |
| **Desbalance** | 212 malignos / 357 benignos (≈ 37 % / 63 %) |

```python
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target          # 30 columnas numéricas
```

> Ventajas: reproducible, sin red, sin limpieza pesada, licencia de uso libre, ampliamente documentado.
> Es el candidato natural para el núcleo del proyecto.

### 4.2 Secundario (opcional) — Heart Disease UCI (Cleveland)

| | |
|---|---|
| **Origen** | UCI ML Repository — `heart+disease` |
| **Página** | <https://archive.ics.uci.edu/dataset/45/heart+disease> |
| **Descarga** | <https://archive.ics.uci.edu/static/public/45/heart+disease.zip> |
| **Archivo útil** | `processed.cleveland.data` (303 filas, 13 features) |
| **Nota** | Valores faltantes codificados como `?`; hay que limpiar. |

Uso: entrenar/evaluar el mismo pipeline sobre un segundo dataset para mostrar **generalización**
y añadir una comparación entre datasets (no entre configuraciones).

### 4.3 Alternativas de respaldo

- **Pima Indians Diabetes** — 768 filas, 8 features.
  - <https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv>
- **CDC Diabetes Health Indicators** — 253 000 filas, 21 features (solo si se quiere escala).
  - <https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators>

> Regla: no mezclar datasets en el mismo experimento. Cada dataset tiene su propio split y sus métricas.

---

## 5. Herramientas y entorno

| Herramienta | Rol |
|---|---|
| **Python 3.12** (vía `uv`) | Runtime |
| **PyTorch** | Definición y entrenamiento del MLP |
| **scikit-learn** | Escalado, split estratificado, métricas, baselines (LogReg / RandomForest) |
| **pandas / numpy** | Manejo de datos |
| **matplotlib / seaborn** | Curvas, matrices de confusión, ROC |
| **Jupyter Lab / Colab** | Notebook entregable |
| *(opcional)* **Gradio / Streamlit** | Demo en vivo |

Instalación:

```bash
uv venv
uv pip install -r requirements.txt
uv run jupyter lab
```

> `uv` crea y gestiona la versión de Python (3.12) de forma aislada; también permite `uv run` sin activar el entorno.

---

## 6. Estructura del repositorio

```
Machine-Learning-Proyecto-Final/
├── AGENTS.md                 # Contexto para agentes de IA
├── README.md
├── requirements.txt
├── docs/
│   ├── PLAN.md               # Este documento
│   ├── 01-problema-y-dataset.md
│   └── 03-conclusiones.md    # Al cierre
├── data/raw/                 # Datasets descargados (no versionado)
├── notebooks/
│   └── proyecto_final.ipynb  # Entregable ejecutable y documentado
├── src/
│   ├── data.py               # Carga, split, escalado
│   ├── model.py              # Definición del MLP
│   ├── train.py              # Loop de entrenamiento + early stopping
│   └── evaluate.py           # Métricas y gráficos
└── demo/                     # Demo en vivo (opcional)
```

---

## 7. Pipeline de Machine Learning

1. **Carga** del dataset (principal; secundario si se alcanza).
2. **Análisis exploratorio (EDA):** distribución de clases, correlaciones, rangos de features.
3. **Split estratificado** `train / val / test = 70 / 15 / 15` con `SEED = 42`.
4. **Escalado** `StandardScaler` **ajustado solo en train** (evitar fuga de datos).
5. **Baselines** con scikit-learn: Regresión Logística y RandomForest (para tener referencia).
6. **MLP en PyTorch:**
   - Entrada: 30 → capas ocultas → salida 2.
   - `CrossEntropyLoss`.
   - Optimizador: **Adam** (config A) y **SGD con momentum** (config B).
   - `early stopping` sobre la pérdida de validación.
7. **Evaluación en test:** accuracy, precision, recall, F1, ROC-AUC, matriz de confusión.
8. **Interpretación:** curvas de pérdida/accuracy, curva ROC, importancia por permutación.
9. **Comparación de configuraciones** en una tabla resumen.
10. **Conclusiones y limitaciones.**

---

## 8. Configuraciones a comparar (mínimo 2)

| Config | Arquitectura | Regularización | Optimizador | Épocas / LR |
|---|---|---|---|---|
| **A** | 30 → 32 → 2 | — | SGD + momentum (0.9) | 100 / 0.01 |
| **B** | 30 → 64 → 32 → 2 | Dropout 0.3 + BatchNorm | Adam | 100 / 1e-3 |

Variables controladas: mismo split, mismo seed, mismo preprocesamiento.
Se comparan **accuracy, F1, ROC-AUC y curvas**; se discute el **sobreajuste** y el **costo computacional**.

*(Opcional: un tercer experimento con/sin `class_weight` para el desbalance.)*

---

## 9. Métricas y visualizaciones

- Matriz de confusión (test).
- `classification_report` (precision / recall / F1 por clase).
- Curva ROC + AUC.
- Curvas de pérdida y accuracy (train vs. val) por época.
- Importancia por permutación sobre las features originales.
- Tabla comparativa de configuraciones.

---

## 10. Mapeo a entregables del docente

| Entregable | Dónde |
|---|---|
| Notebook ejecutable y documentado | `notebooks/Clasificacion_Registros_Medicos.ipynb` |
| Descripción del problema y dataset | `docs/01-problema-y-dataset.md` + sección del notebook |
| Modelo neuronal entrenado | `src/model.py` + notebook |
| Función de pérdida y optimizador | `src/train.py` + notebook (justificación) |
| Métricas y visualizaciones | `src/evaluate.py` + notebook |
| Comparación de ≥ 2 configuraciones | Tabla/sección del notebook |
| Conclusiones y limitaciones | `docs/03-conclusiones.md` + notebook |
| Informe en formato APA (Arial 12) | `docs/Clasificacion_Registros_Medicos_APA.docx` |
| Exposición y demo en vivo | `demo/` + notebook final |

---

## 11. Cronograma (8–12 dic 2026)

| Fecha | Hito |
|---|---|
| **Lun 8** | Scaffold del repo, plan, contexto (este documento). Carga de datasets, EDA. |
| **Mar 9** | Baselines (LogReg / RF), pipeline de datos, primer MLP (config A). |
| **Mié 10** | Config B, entrenamiento y curvas, métricas completas. |
| **Jue 11** | Comparación de configuraciones, interpretación, conclusiones, notebook pulido. |
| **Vie 11 (noche)** | Ensayo de demo, revisión cruzada del grupo, congelado de versión. |
| **Sáb 12** | Exposición y demostración en vivo. |

---

## 12. Riesgos y mitigaciones

| Riesgo | Mitigación |
|---|---|
| Dataset principal demasiado pequeño / fácil | Añadir Heart Disease UCI y comparar generalización |
| Desbalance de clases | Reportar F1/recall; probar `class_weight` |
| Sobreajuste del MLP | Early stopping, Dropout/BatchNorm, curvas train/val |
| Fuga de datos | Escalado ajustado solo en train; split antes de cualquier transformación |
| Falta de tiempo | Núcleo con dataset principal primero; secundario solo si el núcleo está cerrado |
| Reproducibilidad | `SEED = 42` fijo, splits y checkpoints guardados |

---

## 13. Reproducibilidad

- Semilla fija global (`SEED = 42`) para `numpy`, `torch` y `sklearn`.
- Splits estratificados guardados en disco.
- Configuración de cada experimento registrada (arquitectura, optimizador, LR, épocas).
- `requirements.txt` versionado; entorno creado con `uv`.

---

## 14. Roles sugeridos (grupo)

- **Datos y EDA:** carga, limpieza, splits, escalado.
- **Modelo y entrenamiento:** MLP, loop, early stopping.
- **Evaluación e interpretación:** métricas, gráficos, comparación.
- **Documentación y demo:** notebook, conclusiones, exposición.
