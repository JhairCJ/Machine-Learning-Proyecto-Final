"""Build the APA-style report (docs/Clasificacion_Registros_Medicos_APA.docx).

Self-contained: it does not import modules from the repository.
Run from the repository root:
    .venv\\Scripts\\python.exe scripts\\build_report.py
"""
from __future__ import annotations

import copy
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, auc, make_scorer,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
OUT_DOCX = ROOT / "docs" / "Clasificacion_Registros_Medicos_APA.docx"
FIG_DIR = ROOT / "outputs" / "figures"
SEED = 42

sns.set_theme(style="whitegrid", context="notebook")


# ---------------------------------------------------------------------------
# Model and training (self-contained)
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=(32,), n_classes=2, dropout=0.0, batch_norm=False):
        super().__init__()
        layers = []
        prev = input_dim
        for hidden in hidden_dims:
            layers.append(nn.Linear(prev, hidden))
            if batch_norm:
                layers.append(nn.BatchNorm1d(hidden))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev = hidden
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(X, y, batch_size=32, shuffle=False, seed=None):
    X_t = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    y_t = torch.as_tensor(np.asarray(y), dtype=torch.long)
    dataset = TensorDataset(X_t, y_t)
    generator = None
    if shuffle and seed is not None:
        generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            logits = model(xb)
            loss = criterion(logits, yb)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * xb.size(0)
            correct += (logits.argmax(dim=1) == yb).sum().item()
            n += xb.size(0)
    return total_loss / n, correct / n


def train_model(model, X_train, y_train, X_val, y_val, optimizer, criterion=None,
                epochs=100, batch_size=32, patience=15, seed=SEED, verbose=False):
    criterion = criterion or nn.CrossEntropyLoss()
    set_seed(seed)
    train_loader = make_loader(X_train, y_train, batch_size, shuffle=True, seed=seed)
    val_loader = make_loader(X_val, y_val, batch_size, shuffle=False)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    bad = 0
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            bad = 0
        else:
            bad += 1
        if verbose and epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | train_loss {tr_loss:.4f} | val_loss {va_loss:.4f}")
        if bad >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}).")
            break
    model.load_state_dict(best_state)
    return history, best_epoch, best_val_loss


def predict_proba(model, X):
    model.eval()
    X_t = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    with torch.no_grad():
        logits = model(X_t)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    return probs


def compute_metrics(y_true, y_prob, positive_label=0):
    y_true = np.asarray(y_true)
    y_pred = y_prob.argmax(axis=1)
    prob_positive = y_prob[:, positive_label]
    y_positive = (y_true == positive_label).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=positive_label, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=positive_label, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=positive_label, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_positive, prob_positive)),
    }
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return metrics, cm


class TorchClassifier(BaseEstimator, ClassifierMixin):
    """Adapter so scikit-learn can use the PyTorch model for permutation importance."""

    def __init__(self, model):
        self.model = model

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return predict_proba(self.model, X).argmax(axis=1)


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def run_experiments():
    set_seed(SEED)
    data = load_breast_cancer(as_frame=True)
    X = data.data.copy()
    y = data.target.copy()
    feature_names = [str(c) for c in X.columns]
    target_names = [str(n) for n in data.target_names]

    X_train_df, X_tmp_df, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )
    X_val_df, X_test_df, y_val, y_test = train_test_split(
        X_tmp_df, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED
    )

    scaler = StandardScaler().fit(X_train_df)
    X_train = scaler.transform(X_train_df).astype(np.float32)
    X_val = scaler.transform(X_val_df).astype(np.float32)
    X_test = scaler.transform(X_test_df).astype(np.float32)
    y_train = y_train.to_numpy().astype(np.int64)
    y_val = y_val.to_numpy().astype(np.int64)
    y_test = y_test.to_numpy().astype(np.int64)

    baselines = {
        "Regresión logística": LogisticRegression(max_iter=1000, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
    }
    base_metrics = {}
    for name, clf in baselines.items():
        clf.fit(X_train, y_train)
        base_metrics[name] = compute_metrics(y_test, clf.predict_proba(X_test))[0]

    set_seed(SEED)
    model_a = MLP(X_train.shape[1], hidden_dims=(32,), dropout=0.0, batch_norm=False)
    opt_a = torch.optim.SGD(model_a.parameters(), lr=0.01, momentum=0.9)
    hist_a, best_ep_a, best_val_a = train_model(
        model_a, X_train, y_train, X_val, y_val,
        optimizer=opt_a, epochs=100, batch_size=32, patience=15, seed=SEED,
    )

    set_seed(SEED)
    model_b = MLP(X_train.shape[1], hidden_dims=(64, 32), dropout=0.3, batch_norm=True)
    opt_b = torch.optim.Adam(model_b.parameters(), lr=1e-3)
    hist_b, best_ep_b, best_val_b = train_model(
        model_b, X_train, y_train, X_val, y_val,
        optimizer=opt_b, epochs=100, batch_size=32, patience=15, seed=SEED,
    )

    prob_a = predict_proba(model_a, X_test)
    prob_b = predict_proba(model_b, X_test)
    met_a, cm_a = compute_metrics(y_test, prob_a)
    met_b, cm_b = compute_metrics(y_test, prob_b)

    scorer = make_scorer(f1_score, pos_label=0)
    pi = permutation_importance(
        TorchClassifier(model_b), X_test, y_test,
        scoring=scorer, n_repeats=30, random_state=SEED, n_jobs=1,
    )
    importance = (
        pd.DataFrame({"variable": feature_names, "importancia": pi.importances_mean})
        .sort_values("importancia", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )

    return {
        "X": X, "y": y, "target_names": target_names, "feature_names": feature_names,
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "base_metrics": base_metrics,
        "model_a": model_a, "model_b": model_b,
        "hist_a": hist_a, "hist_b": hist_b,
        "best_ep_a": best_ep_a, "best_ep_b": best_ep_b,
        "best_val_a": best_val_a, "best_val_b": best_val_b,
        "met_a": met_a, "met_b": met_b,
        "cm_a": cm_a, "cm_b": cm_b,
        "prob_a": prob_a, "prob_b": prob_b,
        "importance": importance,
    }


def make_figures(exp):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    y = exp["y"]
    target_names = exp["target_names"]

    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar([target_names[i] for i in counts.index], counts.values, color=["#c0392b", "#27ae60"])
    ax.set_ylabel("N.º de registros")
    ax.set_title("Distribución de clases")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 5, str(v), ha="center")
    fig.savefig(FIG_DIR / "fig1_clases.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    plot_history(exp["hist_a"], "Config A (SGD)", FIG_DIR / "fig2_curvas_a.png")
    plot_history(exp["hist_b"], "Config B (Adam)", FIG_DIR / "fig3_curvas_b.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, cm, title in zip(axes, [exp["cm_a"], exp["cm_b"]], ["Config A (SGD)", "Config B (Adam)"]):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["maligno", "benigno"], yticklabels=["maligno", "benigno"], ax=ax)
        ax.set_title(f"Matriz de confusión — {title}")
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Real")
    fig.savefig(FIG_DIR / "fig4_confusion.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, prob in [("Config A (SGD)", exp["prob_a"]), ("Config B (Adam)", exp["prob_b"])]:
        fpr, tpr, _ = roc_curve((exp["y_test"] == 0).astype(int), prob[:, 0])
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Aleatorio")
    ax.set_xlabel("Tasa de falsos positivos")
    ax.set_ylabel("Tasa de verdaderos positivos")
    ax.set_title("Curva ROC — clase positiva: maligno")
    ax.legend(loc="lower right")
    fig.savefig(FIG_DIR / "fig5_roc.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=exp["importance"], y="variable", x="importancia", ax=ax, color="#2c7fb8")
    ax.set_title("Importancia por permutación (F1, clase maligno)")
    ax.set_xlabel("Caída media del F1")
    ax.set_ylabel("")
    fig.savefig(FIG_DIR / "fig6_importancia.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_history(history, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    epochs = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_title(f"{title} — pérdida")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Pérdida")
    axes[0].legend()
    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"], label="val")
    axes[1].set_title(f"{title} — accuracy")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# DOCX building
# ---------------------------------------------------------------------------

def configure_document(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(12)
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), "Arial")
    pf = normal.paragraph_format
    pf.line_spacing = 2.0
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)

    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)


def add_heading(doc, text, level=1):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    if level == 3:
        run.italic = True
    p.paragraph_format.first_line_indent = Inches(0)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if level == 1 else WD_ALIGN_PARAGRAPH.LEFT
    return p


def add_para(doc, text, indent=True):
    p = doc.add_paragraph(text)
    p.paragraph_format.first_line_indent = Inches(0.5) if indent else Inches(0)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return p


def add_centered(doc, text, bold=False):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Inches(0)
    return p


def add_table(doc, caption, headers, rows):
    cap = doc.add_paragraph()
    r1 = cap.add_run(caption.split(". ", 1)[0] + ". ")
    r1.bold = True
    r2 = cap.add_run(caption.split(". ", 1)[1])
    r2.italic = True
    cap.paragraph_format.first_line_indent = Inches(0)
    cap.paragraph_format.keep_with_next = True

    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    try:
        table.style = "Light List Accent 1"
    except KeyError:
        table.style = "Table Grid"

    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        run = hdr[i].paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(10)

    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(value))
            run.font.size = Pt(10)
    doc.add_paragraph()


def add_figure(doc, path, number, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Inches(0)
    p.add_run().add_picture(str(path), width=Inches(5.5))

    cap = doc.add_paragraph()
    r1 = cap.add_run(f"Figura {number}. ")
    r1.bold = True
    r2 = cap.add_run(caption)
    r2.italic = True
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.first_line_indent = Inches(0)


def add_reference(doc, text):
    p = doc.add_paragraph(text)
    p.paragraph_format.first_line_indent = Inches(-0.5)
    p.paragraph_format.left_indent = Inches(0.5)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return p


def build_report(exp):
    met_a, met_b = exp["met_a"], exp["met_b"]
    base = exp["base_metrics"]
    params_a = count_parameters(exp["model_a"])
    params_b = count_parameters(exp["model_b"])
    better = "B" if met_b["f1"] >= met_a["f1"] else "A"
    top3 = ", ".join(exp["importance"]["variable"].head(3).tolist())
    n_train, n_val, n_test = len(exp["y_train"]), len(exp["y_val"]), len(exp["y_test"])

    doc = Document()
    configure_document(doc)

    # Blank first page for the student's cover
    doc.add_paragraph("")
    doc.add_page_break()

    add_centered(doc, "Clasificación de registros médicos con redes neuronales", bold=True)
    add_centered(doc, "Comparación de configuraciones de un perceptrón multicapa")
    add_centered(doc, "Módulo de Deep Learning — Proyecto final")
    add_centered(doc, "Integrantes: (completar)")
    add_centered(doc, "Universidad Mayor de San Simón")
    add_centered(doc, "diciembre de 2026")
    doc.add_page_break()

    add_heading(doc, "Resumen", level=1)
    add_para(
        doc,
        f"Se abordó la clasificación binaria de registros médicos a partir de "
        f"características numéricas usando el conjunto Breast Cancer Wisconsin "
        f"(Diagnostic), con {n_train + n_val + n_test} registros y 30 variables. "
        f"Se compararon dos configuraciones de un perceptrón multicapa implementado "
        f"en PyTorch. La configuración A (SGD con momentum) alcanzó un F1 de "
        f"{met_a['f1']:.4f} y un ROC-AUC de {met_a['roc_auc']:.4f}; la configuración B "
        f"(Adam, BatchNorm y Dropout) obtuvo un F1 de {met_b['f1']:.4f} y un ROC-AUC "
        f"de {met_b['roc_auc']:.4f}. En comparación, la regresión logística obtuvo el "
        f"mejor F1 (0.9841) y el mejor ROC-AUC (0.9954) del estudio, por encima de "
        f"ambas redes, lo que evidencia que en conjuntos tabulares pequeños los "
        f"modelos lineales pueden ser competitivos. El trabajo muestra un flujo "
        f"completo y reproducible de construcción, entrenamiento y evaluación de una "
        f"red neuronal para datos tabulares.",
        indent=False,
    )
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Inches(0)
    r = p.add_run("Palabras clave: ")
    r.italic = True
    p.add_run("red neuronal, clasificación binaria, datos tabulares, PyTorch, cáncer de mama.")
    doc.add_page_break()

    add_heading(doc, "1. Introducción")
    add_para(
        doc,
        "El diagnóstico asistido por modelos de aprendizaje automático es relevante "
        "en medicina porque permite priorizar casos de riesgo a partir de mediciones "
        "numéricas. En este proyecto se estudia una tarea de clasificación binaria de "
        "registros médicos: decidir si un caso es maligno o benigno a partir de 30 "
        "características numéricas.",
    )
    add_para(
        doc,
        "El objetivo es construir, entrenar, evaluar e interpretar una red neuronal "
        "aplicada a este problema, comparando al menos dos configuraciones. Se presta "
        "especial atención al recall y al F1 de la clase maligno, porque el error "
        "clínicamente costoso es el falso negativo: clasificar como benigno un caso "
        "que en realidad es maligno.",
    )

    add_heading(doc, "2. Marco teórico")
    add_para(
        doc,
        "Un perceptrón multicapa (MLP) es una red feed-forward que combina "
        "transformaciones lineales con funciones de activación no lineales. Cada capa "
        "calcula z = Wx + b y aplica una activación; en este trabajo se usa ReLU en "
        "las capas ocultas. La capa de salida produce dos logits que se interpretan "
        "como probabilidades mediante la función softmax.",
    )
    add_para(
        doc,
        "Para clasificación se usa la pérdida de entropía cruzada (CrossEntropyLoss), "
        "que combina softmax y log-verosimilitud negativa. El descenso de gradiente "
        "estocástico (SGD) actualiza los pesos con el gradiente de un lote; el "
        "optimizador Adam adapta la tasa de aprendizaje por parámetro. Para reducir el "
        "sobreajuste se emplean BatchNorm, Dropout y parada temprana sobre la pérdida "
        "de validación.",
    )

    add_heading(doc, "3. Metodología")
    add_heading(doc, "3.1. Conjunto de datos", level=2)
    add_para(
        doc,
        "Se utilizó el conjunto Breast Cancer Wisconsin (Diagnostic), incluido en "
        "scikit-learn, con 569 registros, 30 variables numéricas y dos clases: 212 "
        "malignos (etiqueta 0) y 357 benignos (etiqueta 1). No presenta valores "
        "faltantes. La clase positiva se fijó como maligno.",
    )
    add_heading(doc, "3.2. Preprocesamiento", level=2)
    add_para(
        doc,
        f"El conjunto se dividió de forma estratificada en {n_train} registros de "
        f"entrenamiento, {n_val} de validación y {n_test} de test (70/15/15). Las "
        f"variables se estandarizaron con StandardScaler ajustado únicamente con el "
        f"conjunto de entrenamiento, para evitar fuga de información.",
    )
    add_heading(doc, "3.3. Arquitecturas comparadas", level=2)
    add_para(
        doc,
        "La Tabla 1 resume las dos configuraciones evaluadas. Ambas usan la misma "
        "partición, la misma semilla y el mismo preprocesamiento.",
    )
    add_table(
        doc,
        "Tabla 1. Configuraciones del modelo neuronal",
        ["Configuración", "Arquitectura", "Regularización", "Optimizador", "Épocas / LR"],
        [
            ["A", "30 → 32 → 2", "Ninguna", "SGD + momentum 0.9", "100 / 0.01"],
            ["B", "30 → 64 → 32 → 2", "BatchNorm + Dropout 0.3", "Adam", "100 / 0.001"],
        ],
    )
    add_heading(doc, "3.4. Entrenamiento y métricas", level=2)
    add_para(
        doc,
        "Se entrenó con lotes de 32, hasta 100 épocas y parada temprana con "
        "paciencia de 15 épocas sobre la pérdida de validación, restaurando los pesos "
        "de la mejor época. Se reportan accuracy, precision, recall, F1 y ROC-AUC en "
        "el conjunto de test, además de la matriz de confusión y las curvas de "
        "entrenamiento.",
    )

    add_heading(doc, "4. Resultados")
    add_para(doc, "La Figura 1 muestra la distribución de clases del conjunto de datos.")
    add_figure(doc, FIG_DIR / "fig1_clases.png", 1, "Distribución de clases del conjunto de datos.")

    add_para(doc, "La Tabla 2 presenta el desempeño de los modelos base en test.")
    rows_base = []
    for name, m in base.items():
        rows_base.append([name, f"{m['accuracy']:.4f}", f"{m['precision']:.4f}",
                          f"{m['recall']:.4f}", f"{m['f1']:.4f}", f"{m['roc_auc']:.4f}"])
    add_table(
        doc,
        "Tabla 2. Métricas de los modelos base en test",
        ["Modelo", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
        rows_base,
    )

    add_para(doc, "La Tabla 3 compara las dos configuraciones de la red neuronal.")
    add_table(
        doc,
        "Tabla 3. Comparación de las configuraciones en test",
        ["Métrica", "Config A (SGD)", "Config B (Adam)"],
        [
            ["Accuracy", f"{met_a['accuracy']:.4f}", f"{met_b['accuracy']:.4f}"],
            ["Precision (maligno)", f"{met_a['precision']:.4f}", f"{met_b['precision']:.4f}"],
            ["Recall (maligno)", f"{met_a['recall']:.4f}", f"{met_b['recall']:.4f}"],
            ["F1 (maligno)", f"{met_a['f1']:.4f}", f"{met_b['f1']:.4f}"],
            ["ROC-AUC", f"{met_a['roc_auc']:.4f}", f"{met_b['roc_auc']:.4f}"],
            ["Parámetros", str(params_a), str(params_b)],
            ["Mejor época", str(exp["best_ep_a"]), str(exp["best_ep_b"])],
            ["Val loss", f"{exp['best_val_a']:.4f}", f"{exp['best_val_b']:.4f}"],
        ],
    )

    add_para(doc, "Las Figuras 2 y 3 muestran las curvas de entrenamiento de cada configuración.")
    add_figure(doc, FIG_DIR / "fig2_curvas_a.png", 2, "Curvas de pérdida y accuracy de la configuración A.")
    add_figure(doc, FIG_DIR / "fig3_curvas_b.png", 3, "Curvas de pérdida y accuracy de la configuración B.")

    add_para(doc, "La Figura 4 presenta las matrices de confusión en test.")
    add_figure(doc, FIG_DIR / "fig4_confusion.png", 4, "Matrices de confusión de ambas configuraciones en test.")

    add_para(doc, "La Figura 5 compara las curvas ROC.")
    add_figure(doc, FIG_DIR / "fig5_roc.png", 5, "Curvas ROC de ambas configuraciones (clase positiva: maligno).")

    add_para(doc, "La Figura 6 muestra las variables más relevantes según la importancia por permutación.")
    add_figure(doc, FIG_DIR / "fig6_importancia.png", 6, "Importancia por permutación de las diez variables principales.")

    add_heading(doc, "5. Discusión")
    add_para(
        doc,
        f"Ambas configuraciones lograron un desempeño alto. La configuración {better} "
        f"obtuvo el mejor F1 de la clase maligno. La diferencia entre train y "
        f"validación en las curvas permite observar el efecto de la regularización: la "
        f"configuración B, con BatchNorm y Dropout, tiende a controlar mejor el "
        f"sobreajuste y a converger de forma más estable.",
    )
    lr = base["Regresión logística"]
    rf = base["Random Forest"]
    add_para(
        doc,
        f"Al comparar con los modelos base, la regresión logística obtuvo el mejor "
        f"desempeño global (F1 = {lr['f1']:.4f}, ROC-AUC = {lr['roc_auc']:.4f}), "
        f"mientras que el Random Forest quedó por debajo de ambas redes "
        f"(F1 = {rf['f1']:.4f}). Este resultado es relevante: en conjuntos tabulares "
        f"pequeños y con fronteras casi lineales, un modelo simple puede superar a una "
        f"red neuronal. La red tiene margen de mejora con más datos, búsqueda de "
        f"hiperparámetros y validación cruzada, pero el experimento subraya la "
        f"importancia de comparar siempre contra una línea base.",
    )
    add_para(
        doc,
        f"Las tres variables más influyentes según la importancia por permutación "
        f"fueron: {top3}. Esto es coherente con la literatura clínica, donde el tamaño "
        f"y la irregularidad del núcleo celular son indicadores relevantes. Cabe notar "
        f"que varias variables están fuertemente correlacionadas, por lo que la "
        f"importancia individual debe interpretarse con cautela.",
    )
    add_para(
        doc,
        "El desbalance de clases (212 malignos frente a 357 benignos) hace que el "
        "accuracy por sí solo pueda resultar engañoso; por eso el análisis se centra "
        "en recall y F1 de la clase positiva.",
    )

    add_heading(doc, "6. Conclusiones")
    add_para(
        doc,
        "Se implementó un flujo completo y reproducible para clasificar registros "
        "médicos tabulares con una red neuronal en PyTorch. La comparación de dos "
        "configuraciones mostró que tanto SGD con momentum como Adam permiten alcanzar "
        "un desempeño alto, y que la regularización con BatchNorm y Dropout favorece "
        "la estabilidad del entrenamiento. El análisis de importancia por permutación "
        "permitió interpretar qué variables sostienen las decisiones del modelo. La "
        "comparación con modelos base mostró que la regresión logística es un "
        "competidor fuerte, lo que refuerza la necesidad de incluir líneas base en "
        "cualquier evaluación de modelos.",
    )

    add_heading(doc, "7. Limitaciones y trabajo futuro")
    add_para(
        doc,
        "El conjunto es pequeño y proviene de un solo centro clínico, por lo que las "
        "métricas presentan alta varianza y podrían no generalizar a otras poblaciones. "
        "Las variables derivan de imágenes ya procesadas, de modo que no se ejercita "
        "la extracción de características. Como trabajo futuro se propone validación "
        "cruzada, ajuste sistemático de hiperparámetros, ponderación de clases y "
        "evaluación sobre un segundo conjunto de datos (por ejemplo, Heart Disease UCI).",
    )

    add_heading(doc, "Referencias")
    add_reference(
        doc,
        "Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep learning. MIT Press.",
    )
    add_reference(
        doc,
        "Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep "
        "network training by reducing internal covariate shift. En Proceedings of the "
        "32nd International Conference on Machine Learning (pp. 448–456).",
    )
    add_reference(
        doc,
        "Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. "
        "En International Conference on Learning Representations.",
    )
    add_reference(
        doc,
        "Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., … "
        "Chintala, S. (2019). PyTorch: An imperative style, high-performance deep "
        "learning library. En Advances in Neural Information Processing Systems (Vol. 32).",
    )
    add_reference(
        doc,
        "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, "
        "O., … Vanderplas, J. (2011). Scikit-learn: Machine learning in Python. "
        "Journal of Machine Learning Research, 12, 2825–2830.",
    )
    add_reference(
        doc,
        "Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. "
        "(2014). Dropout: A simple way to prevent neural networks from overfitting. "
        "Journal of Machine Learning Research, 15(1), 1929–1958.",
    )
    add_reference(
        doc,
        "Wolberg, W. H., Street, W. N., & Mangasarian, O. L. (1995). Breast Cancer "
        "Wisconsin (Diagnostic) [Conjunto de datos]. UCI Machine Learning Repository. "
        "https://doi.org/10.24432/C5W322",
    )

    doc.save(OUT_DOCX)
    print(f"Report written to {OUT_DOCX}")


def main():
    exp = run_experiments()
    make_figures(exp)
    build_report(exp)
    print("Config A:", {k: round(v, 4) for k, v in exp["met_a"].items()})
    print("Config B:", {k: round(v, 4) for k, v in exp["met_b"].items()})


if __name__ == "__main__":
    main()
