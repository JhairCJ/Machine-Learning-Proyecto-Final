# Clasificación de registros médicos con redes neuronales

> Repositorio: **Machine-Learning-Proyecto-Final** · Módulo de Deep Learning.

Proyecto final del **Módulo de Deep Learning**: clasificación binaria de registros médicos tabulares con un perceptrón multicapa (PyTorch), comparando dos configuraciones.

Clasificación binaria de registros clínicos tabulares con una red neuronal (MLP) en PyTorch, comparando al menos dos configuraciones de arquitectura/entrenamiento.

| | |
|---|---|
| **Tema** | #3 — Clasificación de registros médicos mediante características numéricas |
| **Dataset principal** | Breast Cancer Wisconsin (Diagnostic) — incluido en scikit-learn |
| **Dataset secundario (opcional)** | Heart Disease UCI (Cleveland) |
| **Stack** | Python, PyTorch, scikit-learn, pandas, matplotlib |
| **Entrega** | Sábado 12 de diciembre de 2026 |

## Documentación

- [`docs/PLAN.md`](docs/PLAN.md) — plan completo: fuentes de datos, descargas, herramientas, cronograma y mapeo de entregables.
- [`docs/01-problema-y-dataset.md`](docs/01-problema-y-dataset.md) — descripción del problema y del conjunto de datos.
- [`AGENTS.md`](AGENTS.md) — contexto del proyecto para agentes de IA.

## Estructura

```
.
├── AGENTS.md              # Contexto para agentes de IA
├── README.md
├── requirements.txt
├── docs/
│   ├── PLAN.md
│   ├── 01-problema-y-dataset.md
│   ├── 03-conclusiones.md
│   └── Clasificacion_Registros_Medicos_APA.docx   # Entregable APA (Arial 12, 1.ª página en blanco)
├── data/raw/              # Datos crudos (no versionados)
├── notebooks/
│   └── Clasificacion_Registros_Medicos.ipynb   # Entregable ejecutable y documentado
├── src/                   # data.py, model.py, train.py, evaluate.py
├── scripts/               # build_notebook.py, build_report.py
├── outputs/figures/       # Figuras generadas (no versionado)
└── demo/                  # Demostración en vivo
```

## Inicio rápido

```bash
uv venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe -m ipykernel install --user --name ml-final --display-name "Python (ml-final)"
```

## Generar los entregables

```bash
# 1) Notebook (crear y ejecutar con salidas)
.venv/Scripts/python.exe scripts/build_notebook.py
.venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=ml-final notebooks/Clasificacion_Registros_Medicos.ipynb

# 2) Informe APA en Word (figuras + tablas incluidas)
.venv/Scripts/python.exe scripts/build_report.py
```

> El dataset principal no requiere descarga: se carga con `sklearn.datasets.load_breast_cancer()`.
