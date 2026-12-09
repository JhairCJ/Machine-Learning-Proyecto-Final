"""Generate the final project notebook (notebooks/proyecto_final.ipynb).

Run from the repository root:  .venv\\Scripts\\python.exe scripts\\build_notebook.py
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "Clasificacion_Registros_Medicos.ipynb"


def build() -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    def md(src: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(src.strip()))

    def code(src: str) -> None:
        cells.append(nbf.v4.new_code_cell(src.strip()))

    md(
        """
# Clasificación de registros médicos con redes neuronales

**Módulo de Deep Learning — Proyecto final**

- **Integrantes:** _(completar)_
- **Docente:** _(completar)_
- **Fecha:** diciembre de 2026

---

Este notebook implementa, entrena y compara **dos configuraciones** de una red
neuronal *Multilayer Perceptron* (MLP) para clasificar registros médicos tabulares.
Se usa el conjunto de datos público **Breast Cancer Wisconsin (Diagnostic)**.
"""
    )

    md(
        """
## 1. Introducción y objetivo

El problema consiste en clasificar cada registro médico como **maligno** o
**benigno** a partir de 30 características numéricas (radio, textura, perímetro,
área, concavidad, etc.). Es una tarea de **clasificación binaria supervisada**.

Objetivos del trabajo:

1. Construir un *pipeline* reproducible de datos (partición y escalado sin fuga).
2. Entrenar un MLP en PyTorch con `CrossEntropyLoss`.
3. Comparar dos configuraciones de arquitectura y optimizador.
4. Evaluar con métricas adecuadas al desbalance de clases.
5. Interpretar el modelo e identificar sus limitaciones.

> El error clínicamente costoso es el **falso negativo** (clasificar como benigno un
> caso maligno), por eso la **clase positiva es `maligno` (etiqueta 0)** y se
> presta especial atención al *recall* y al F1 de esa clase.
"""
    )

    md("## 2. Configuración del entorno")
    code(
        """
%matplotlib inline
import sys, pathlib
ROOT = pathlib.Path.cwd()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, make_scorer

from src.data import load_dataset, stratified_splits, SEED
from src.model import MLP, count_parameters
from src.train import train_model, set_seed
from src.evaluate import compute_metrics, predict_proba

set_seed(SEED)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110
pd.set_option("display.max_columns", 40)

print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("pandas:", pd.__version__)
print("Semilla global:", SEED)
"""
    )

    md(
        """
## 3. Conjunto de datos

**Breast Cancer Wisconsin (Diagnostic)** (Wolberg, Street y Mangasarian, 1995),
disponible en scikit-learn. Contiene 569 registros con 30 variables numéricas y
una etiqueta binaria. En la codificación de scikit-learn: **0 = maligno** (212
casos) y **1 = benigno** (357 casos).
"""
    )
    code(
        """
X, y, target_names = load_dataset()
print("Registros:", X.shape[0], "| Variables numéricas:", X.shape[1])
print("Clases:", target_names, "(0 = maligno, 1 = benigno)")

conteo = y.value_counts().sort_index()
conteo.index = [target_names[i] for i in conteo.index]
print(conteo)
X.head()
"""
    )

    md("### 3.1 Distribución de clases")
    code(
        """
fig, ax = plt.subplots(figsize=(5, 3.5))
conteo_plot = y.value_counts().sort_index()
etiquetas = [target_names[i] for i in conteo_plot.index]
ax.bar(etiquetas, conteo_plot.values, color=["#c0392b", "#27ae60"])
ax.set_ylabel("N.º de registros")
ax.set_title("Distribución de clases")
for i, v in enumerate(conteo_plot.values):
    ax.text(i, v + 5, str(v), ha="center")
plt.tight_layout()
plt.show()
"""
    )

    md(
        """
### 3.2 Estadísticos descriptivos

Se revisan media, desviación estándar, mínimo y máximo de las primeras variables
para detectar escalas muy distintas, lo que justifica el escalado posterior.
"""
    )
    code(
        """
resumen = X.describe().T[["mean", "std", "min", "max"]]
resumen.index.name = "variable"
resumen.round(3).head(12)
"""
    )

    md(
        """
### 3.3 Correlación entre variables

Varias variables están fuertemente correlacionadas (por ejemplo, radio, perímetro
y área). Esto no rompe un MLP, pero conviene tenerlo presente al interpretar la
importancia de las variables.
"""
    )
    code(
        """
seleccion = [
    "mean radius", "mean texture", "mean perimeter", "mean area",
    "mean smoothness", "mean concavity", "worst radius", "worst area",
    "worst concave points", "worst symmetry",
]
fig, ax = plt.subplots(figsize=(7.5, 6))
corr = X[seleccion].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
            square=True, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title("Correlación entre una selección de variables")
plt.tight_layout()
plt.show()
"""
    )

    md(
        """
## 4. Preprocesamiento y partición

Se divide el conjunto de forma **estratificada** en 70 % entrenamiento, 15 %
validación y 15 % test. El `StandardScaler` se **ajusta solo con el conjunto de
entrenamiento** y luego se aplica a validación y test, para evitar fuga de
información (*data leakage*).
"""
    )
    code(
        """
splits = stratified_splits(X, y)
print("Entrenamiento:", splits.X_train.shape)
print("Validación:   ", splits.X_val.shape)
print("Test:         ", splits.X_test.shape)
print("Balance en train:", dict(zip(["maligno", "benigno"], np.bincount(splits.y_train))))
"""
    )
    code(
        """
print("Media (train, primeras 5):", np.round(splits.scaler.mean_[:5], 2))
print("Desv. (train, primeras 5):", np.round(splits.scaler.scale_[:5], 2))
print("Media tras escalar:", np.round(splits.X_train.mean(axis=0)[:5], 4))
print("Desv. tras escalar:", np.round(splits.X_train.std(axis=0)[:5], 4))
"""
    )

    md(
        """
## 5. Modelos base

Antes de la red neuronal se entrenan dos modelos clásicos de scikit-learn como
referencia. Se entrenan con el conjunto de entrenamiento y se evalúan con el de
validación.
"""
    )
    code(
        """
baselines = {
    "Regresión logística": LogisticRegression(max_iter=1000, random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
}
filas_base = []
baseline_models = {}
for nombre, clf in baselines.items():
    clf.fit(splits.X_train, splits.y_train)
    prob = clf.predict_proba(splits.X_val)
    met, _ = compute_metrics(splits.y_val, prob)
    baseline_models[nombre] = clf
    filas_base.append({"Modelo": nombre, **met})

tabla_base = pd.DataFrame(filas_base).set_index("Modelo")
tabla_base.round(4)
"""
    )

    md(
        """
## 6. Modelo neuronal (MLP)

Se implementa una red *feed-forward* con activaciones ReLU y salida de dos clases.
La función de pérdida es `CrossEntropyLoss` (adecuada para clasificación
multiclase con logits) y el entrenamiento usa *early stopping* sobre la pérdida de
validación, restaurando los pesos de la mejor época.
"""
    )
    code(
        """
input_dim = splits.X_train.shape[1]
print("Dimensión de entrada:", input_dim)
print("Clases de salida: 2")
print("Pérdida: CrossEntropyLoss")
"""
    )

    md(
        """
### 6.1 Configuración A — SGD

Arquitectura simple (`30 → 32 → 2`), sin regularización, optimizador **SGD con
momentum 0.9** y tasa de aprendizaje 0.01.
"""
    )
    code(
        """
set_seed(SEED)
model_a = MLP(input_dim, hidden_dims=(32,), dropout=0.0, batch_norm=False)
optimizer_a = torch.optim.SGD(model_a.parameters(), lr=0.01, momentum=0.9)
print(model_a)
print("Parámetros entrenables:", count_parameters(model_a))

hist_a, best_epoch_a, best_val_a = train_model(
    model_a, splits.X_train, splits.y_train, splits.X_val, splits.y_val,
    optimizer=optimizer_a, epochs=100, batch_size=32, patience=15, seed=SEED, verbose=True,
)
print(f"Mejor época: {best_epoch_a} | val_loss: {best_val_a:.4f}")
"""
    )
    code(
        """
def plot_history(history, title):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    epochs = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_title(f"{title} — pérdida")
    axes[0].set_xlabel("Época"); axes[0].set_ylabel("Pérdida"); axes[0].legend()
    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"], label="val")
    axes[1].set_title(f"{title} — accuracy")
    axes[1].set_xlabel("Época"); axes[1].set_ylabel("Accuracy"); axes[1].legend()
    plt.tight_layout(); plt.show()

plot_history(hist_a, "Config A (SGD)")
"""
    )

    md(
        """
### 6.2 Configuración B — Adam + BatchNorm + Dropout

Arquitectura más profunda (`30 → 64 → 32 → 2`) con `BatchNorm1d`, `Dropout` de
0.3 y optimizador **Adam** con tasa de aprendizaje 0.001.
"""
    )
    code(
        """
set_seed(SEED)
model_b = MLP(input_dim, hidden_dims=(64, 32), dropout=0.3, batch_norm=True)
optimizer_b = torch.optim.Adam(model_b.parameters(), lr=1e-3)
print(model_b)
print("Parámetros entrenables:", count_parameters(model_b))

hist_b, best_epoch_b, best_val_b = train_model(
    model_b, splits.X_train, splits.y_train, splits.X_val, splits.y_val,
    optimizer=optimizer_b, epochs=100, batch_size=32, patience=15, seed=SEED, verbose=True,
)
print(f"Mejor época: {best_epoch_b} | val_loss: {best_val_b:.4f}")
"""
    )
    code(
        """
plot_history(hist_b, "Config B (Adam)")
"""
    )

    md(
        """
## 7. Evaluación final en el conjunto de test

El conjunto de test no se usó durante el entrenamiento ni la selección de
hiperparámetros. Se reportan *accuracy*, *precision*, *recall*, F1 y ROC-AUC,
tomando **maligno** como clase positiva.
"""
    )
    code(
        """
resultados = {}
for nombre, clf in baseline_models.items():
    resultados[nombre] = compute_metrics(splits.y_test, clf.predict_proba(splits.X_test))[0]
resultados["MLP — Config A (SGD)"] = compute_metrics(splits.y_test, predict_proba(model_a, splits.X_test))[0]
resultados["MLP — Config B (Adam)"] = compute_metrics(splits.y_test, predict_proba(model_b, splits.X_test))[0]

tabla_test = pd.DataFrame(resultados).T
tabla_test.round(4)
"""
    )
    code(
        """
prob_a = predict_proba(model_a, splits.X_test)
prob_b = predict_proba(model_b, splits.X_test)
_, cm_a = compute_metrics(splits.y_test, prob_a)
_, cm_b = compute_metrics(splits.y_test, prob_b)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, cm, titulo in zip(axes, [cm_a, cm_b], ["Config A (SGD)", "Config B (Adam)"]):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["maligno", "benigno"],
                yticklabels=["maligno", "benigno"], ax=ax)
    ax.set_title(f"Matriz de confusión — {titulo}")
    ax.set_xlabel("Predicción"); ax.set_ylabel("Real")
plt.tight_layout(); plt.show()
"""
    )
    code(
        """
from sklearn.metrics import roc_curve, auc

fig, ax = plt.subplots(figsize=(5.5, 4.5))
for nombre, prob in [("Config A (SGD)", prob_a), ("Config B (Adam)", prob_b)]:
    fpr, tpr, _ = roc_curve((splits.y_test == 0).astype(int), prob[:, 0])
    ax.plot(fpr, tpr, label=f"{nombre} (AUC = {auc(fpr, tpr):.3f})")
ax.plot([0, 1], [0, 1], "k--", label="Aleatorio")
ax.set_xlabel("Tasa de falsos positivos")
ax.set_ylabel("Tasa de verdaderos positivos")
ax.set_title("Curva ROC — clase positiva: maligno")
ax.legend(loc="lower right")
plt.tight_layout(); plt.show()
"""
    )

    md(
        """
## 8. Comparación de configuraciones

Se comparan las dos configuraciones en test junto con el tamaño del modelo y el
comportamiento del entrenamiento.
"""
    )
    code(
        """
met_a = resultados["MLP — Config A (SGD)"]
met_b = resultados["MLP — Config B (Adam)"]

comparacion = pd.DataFrame({
    "Config A (SGD)": {**met_a, "parámetros": count_parameters(model_a),
                       "mejor época": best_epoch_a, "val_loss": best_val_a},
    "Config B (Adam)": {**met_b, "parámetros": count_parameters(model_b),
                        "mejor época": best_epoch_b, "val_loss": best_val_b},
}).round(4)
comparacion
"""
    )

    md(
        """
## 9. Interpretación: importancia por permutación

Se mide cuánto cae el F1 de la clase maligno al permutar cada variable en el
conjunto de test. Una caída mayor indica una variable más relevante para el
modelo.
"""
    )
    code(
        """
from sklearn.base import BaseEstimator, ClassifierMixin

class TorchClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, model):
        self.model = model
    def fit(self, X, y=None):
        return self
    def predict(self, X):
        return predict_proba(self.model, X).argmax(axis=1)

scorer = make_scorer(f1_score, pos_label=0)
pi = permutation_importance(
    TorchClassifier(model_b), splits.X_test, splits.y_test,
    scoring=scorer, n_repeats=30, random_state=SEED, n_jobs=1,
)
importancia = pd.DataFrame({
    "variable": splits.feature_names,
    "importancia": pi.importances_mean,
}).sort_values("importancia", ascending=False).head(10)
importancia
"""
    )
    code(
        """
fig, ax = plt.subplots(figsize=(7, 4.5))
sns.barplot(data=importancia, y="variable", x="importancia", ax=ax, color="#2c7fb8")
ax.set_title("Importancia por permutación (F1, clase maligno)")
ax.set_xlabel("Caída media del F1"); ax.set_ylabel("")
plt.tight_layout(); plt.show()
"""
    )

    md(
        """
## 10. Conclusiones y limitaciones

- Ambas configuraciones alcanzan un desempeño alto y un F1 de la clase maligno muy
  similar, coherente con la separabilidad del conjunto de datos.
- La comparación con los **modelos base** mostró que la **regresión logística** obtuvo
  el mejor F1 y ROC-AUC, por encima de ambas redes: en datos tabulares pequeños los
  modelos simples pueden ser competitivos, por lo que siempre conviene comparar
  contra una línea base.
- La configuración A (SGD) obtiene mayor **recall** de la clase maligno, mientras que
  la configuración B (Adam + BatchNorm + Dropout) obtiene mayor **precision** y
  ROC-AUC; esta diferencia ilustra el compromiso entre *recall* y *precision*.
- El **recall** de la clase maligno es la métrica clave: un falso negativo
  (caso maligno clasificado como benigno) es el error más costoso.
- **Limitaciones:** el conjunto es pequeño (569 registros) y proviene de un solo
  centro; las métricas tienen alta varianza. Las variables derivan de imágenes ya
  procesadas, por lo que no se ejercita la extracción de características.
- **Trabajo futuro:** validación cruzada, ajuste sistemático de hiperparámetros,
  ponderación de clases y prueba sobre un segundo conjunto (por ejemplo, Heart
  Disease UCI).
"""
    )

    md("## 11. Reproducibilidad")
    code(
        """
import sklearn, matplotlib
print("Python:", sys.version.split()[0])
print("torch:", torch.__version__)
print("scikit-learn:", sklearn.__version__)
print("numpy:", np.__version__)
print("pandas:", pd.__version__)
print("Semilla global:", SEED)
"""
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "name": "ml-final",
            "display_name": "Python (ml-final)",
            "language": "python",
        },
        "language_info": {"name": "python"},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(OUT))
    print(f"Notebook written to {OUT} with {len(cells)} cells.")


if __name__ == "__main__":
    build()
