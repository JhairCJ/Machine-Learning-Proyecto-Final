# Machine-Learning-Proyecto-Final

Proyecto final del **Módulo de Deep Learning** — *Clasificación de registros médicos mediante características numéricas*.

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
├── docs/                  # Plan, descripción del problema, conclusiones
├── data/raw/              # Datos crudos (no versionados)
├── notebooks/             # Notebook ejecutable y documentado (entregable)
├── src/                   # Código reutilizable: datos, modelo, entrenamiento
└── demo/                  # Demostración en vivo
```

## Inicio rápido

```bash
uv venv
uv pip install -r requirements.txt
uv run jupyter lab
```

> El dataset principal no requiere descarga: se carga con `sklearn.datasets.load_breast_cancer()`.
