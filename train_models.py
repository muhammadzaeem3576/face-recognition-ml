"""Train and evaluate the supervised face-recognition models.

Main experiment
---------------
Olivetti Faces (400 images, 40 people) with an exact stratified
280 train / 60 validation / 60 test split (70% / 15% / 15%).
The scaler and PCA (Eigenfaces) are fitted on the training part only for
model tuning and validation.  After the best settings are chosen, each model
is refitted on train+validation and evaluated once on the held-out test set.

Secondary experiment
--------------------
Labeled Faces in the Wild (LFW), if it can be downloaded.  Failure to
download LFW is recorded honestly in results/summary.json; no LFW result is
invented.

Run:
    python train_models.py
    python train_models.py --skip-lfw
"""

from __future__ import annotations

import argparse
import json
import socket
import time
import warnings
from collections import Counter
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_lfw_people, fetch_olivetti_faces
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"
RANDOM_STATE = 42
PCA_COMPONENTS = 100
NAVY = "#0B1220"
TEAL = "#14B8A6"
BLUE = "#2563EB"
GREY = "#64748B"


def metric_dict(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def model_definitions() -> dict:
    """Seven proposal models with small, sensible tuning grids."""
    return {
        "KNN": (
            KNeighborsClassifier(),
            {"n_neighbors": [1, 3, 5], "weights": ["uniform", "distance"]},
        ),
        "Naive Bayes": (
            GaussianNB(),
            {"var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {
                "max_depth": [5, 10, 20, None],
                "min_samples_leaf": [1, 2],
                "criterion": ["gini", "entropy"],
            },
        ),
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, solver="lbfgs"),
            {"C": [0.01, 0.1, 1, 10]},
        ),
        "SVM": (
            SVC(random_state=RANDOM_STATE),
            {
                "C": [0.1, 1, 10, 100],
                "gamma": ["scale", 0.001, 0.01],
                "kernel": ["rbf"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
            ),
            {"max_depth": [10, 20, None], "min_samples_leaf": [1, 2]},
        ),
        "ANN (MLP)": (
            MLPClassifier(max_iter=600, random_state=RANDOM_STATE),
            {
                "hidden_layer_sizes": [(100,), (150,), (100, 50)],
                "alpha": [0.0001, 0.001, 0.01],
                "learning_rate_init": [0.001],
            },
        ),
    }


def save_sample_faces(images, y, path: Path) -> None:
    fig, axes = plt.subplots(4, 10, figsize=(12, 5))
    chosen = []
    for person in range(40):
        chosen.append(int(np.where(y == person)[0][0]))
    for ax, idx in zip(axes.ravel(), chosen):
        ax.imshow(images[idx], cmap="gray")
        ax.set_title(f"P{y[idx] + 1}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Olivetti Faces: one sample from each of the 40 people", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_eigenfaces(pca: PCA, path: Path) -> None:
    fig, axes = plt.subplots(3, 5, figsize=(10, 6))
    for i, ax in enumerate(axes.ravel()):
        ax.imshow(pca.components_[i].reshape(64, 64), cmap="gray")
        ax.set_title(f"Eigenface {i + 1}", fontsize=9)
        ax.axis("off")
    fig.suptitle("First 15 Eigenfaces (PCA components)", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_pca_variance(pca: PCA, path: Path) -> None:
    cumulative = np.cumsum(pca.explained_variance_ratio_) * 100
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(range(1, len(cumulative) + 1), cumulative, color=TEAL, linewidth=2.5)
    ax.fill_between(range(1, len(cumulative) + 1), cumulative, color=TEAL, alpha=0.12)
    for target in (80, 90, 95):
        idx = int(np.argmax(cumulative >= target)) + 1
        ax.axhline(target, color=GREY, linestyle="--", linewidth=1)
        ax.annotate(f"{target}% at {idx}", (idx, target), textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax.set_xlabel("Number of PCA components")
    ax.set_ylabel("Cumulative explained variance (%)")
    ax.set_title("PCA explained variance on Olivetti training data", weight="bold")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_model_chart(results: pd.DataFrame, path: Path) -> None:
    ordered = results.sort_values("test_f1_macro", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(len(ordered))
    ax.barh(y_pos - 0.2, ordered["test_accuracy"] * 100, height=0.4, color=NAVY, label="Accuracy")
    ax.barh(y_pos + 0.2, ordered["test_f1_macro"] * 100, height=0.4, color=TEAL, label="Macro F1")
    for i, (_, row) in enumerate(ordered.iterrows()):
        ax.text(row["test_accuracy"] * 100 + 0.7, i - 0.2, f"{row['test_accuracy']*100:.1f}%", va="center", fontsize=9)
        ax.text(row["test_f1_macro"] * 100 + 0.7, i + 0.2, f"{row['test_f1_macro']*100:.1f}%", va="center", fontsize=9)
    ax.set_yticks(y_pos, ordered["model"])
    ax.set_xlim(0, 112)
    ax.set_xlabel("Held-out test score (%)")
    ax.set_title("Olivetti Faces: model comparison on the test set", weight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(y_true, y_pred, title: str, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(40)))
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xlabel("Predicted person")
    ax.set_ylabel("Actual person")
    ax.set_title(title, weight="bold")
    ticks = list(range(0, 40, 2))
    ax.set_xticks(ticks, [str(t + 1) for t in ticks], fontsize=8)
    ax.set_yticks(ticks, [str(t + 1) for t in ticks], fontsize=8)
    for i in range(40):
        if cm[i, i] > 0:
            ax.text(i, i, str(cm[i, i]), ha="center", va="center", fontsize=7, color="white")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_olivetti() -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading Olivetti Faces...")
    data = fetch_olivetti_faces(shuffle=False)
    X, y, images = data.data.astype(np.float32), data.target.astype(int), data.images
    print(f"Olivetti shape: X={X.shape}, people={len(np.unique(y))}")

    # Exact 280 / 60 / 60 stratified split.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=120, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=60, stratify=y_temp, random_state=RANDOM_STATE
    )
    print(f"Split: train={len(y_train)}, validation={len(y_val)}, test={len(y_test)}")

    save_sample_faces(images, y, RESULTS_DIR / "sample_faces.png")

    # Fit preprocessing on training data only (no test leakage).
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    pca = PCA(n_components=PCA_COMPONENTS, whiten=True, random_state=RANDOM_STATE)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_val_pca = pca.transform(scaler.transform(X_val))
    X_test_pca = pca.transform(scaler.transform(X_test))
    variance_100 = float(np.sum(pca.explained_variance_ratio_) * 100)
    print(f"PCA: {PCA_COMPONENTS} components explain {variance_100:.2f}% variance")
    save_eigenfaces(pca, RESULTS_DIR / "eigenfaces.png")
    save_pca_variance(pca, RESULTS_DIR / "pca_variance.png")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    fitted_for_test = {}
    predictions = {}

    for name, (estimator, grid) in model_definitions().items():
        started = time.time()
        print(f"Tuning {name}...")
        search = GridSearchCV(estimator, grid, cv=cv, scoring="accuracy", n_jobs=-1)
        search.fit(X_train_pca, y_train)
        best = search.best_estimator_
        train_metrics = metric_dict(y_train, best.predict(X_train_pca))
        val_metrics = metric_dict(y_val, best.predict(X_val_pca))

        # Refit the selected settings on train+validation for the final test.
        X_train_val = np.vstack([X_train, X_val])
        y_train_val = np.concatenate([y_train, y_val])
        final_scaler = StandardScaler()
        final_pca = PCA(
            n_components=PCA_COMPONENTS, whiten=True, random_state=RANDOM_STATE
        )
        X_train_val_pca = final_pca.fit_transform(final_scaler.fit_transform(X_train_val))
        X_test_final_pca = final_pca.transform(final_scaler.transform(X_test))
        from sklearn.base import clone

        final_model = clone(best)
        final_model.fit(X_train_val_pca, y_train_val)
        y_pred = final_model.predict(X_test_final_pca)
        test_metrics = metric_dict(y_test, y_pred)
        predictions[name] = y_pred
        fitted_for_test[name] = (final_scaler, final_pca, final_model)

        row = {
            "model": name,
            "best_params": json.dumps(
                {k: str(v) for k, v in search.best_params_.items()}
            ),
            "cv_accuracy": float(search.best_score_),
            "train_accuracy": train_metrics["accuracy"],
            "validation_accuracy": val_metrics["accuracy"],
            "validation_f1_macro": val_metrics["f1_macro"],
            "test_accuracy": test_metrics["accuracy"],
            "test_precision_macro": test_metrics["precision_macro"],
            "test_recall_macro": test_metrics["recall_macro"],
            "test_f1_macro": test_metrics["f1_macro"],
            "test_errors": int(np.sum(y_pred != y_test)),
            "training_seconds": round(time.time() - started, 2),
        }
        rows.append(row)
        print(
            f"  CV={row['cv_accuracy']:.3f}  Val F1={row['validation_f1_macro']:.3f}  "
            f"Test Acc={row['test_accuracy']:.3f}  Test F1={row['test_f1_macro']:.3f}"
        )

    results = pd.DataFrame(rows)
    # Best model is selected by validation F1 (CV accuracy breaks ties),
    # not by looking at the test set.
    best_row = results.sort_values(
        ["validation_f1_macro", "validation_accuracy", "cv_accuracy"],
        ascending=False,
    ).iloc[0]
    best_name = str(best_row["model"])
    results = results.sort_values("test_f1_macro", ascending=False).reset_index(drop=True)
    results.to_csv(RESULTS_DIR / "model_results.csv", index=False)
    save_model_chart(results, RESULTS_DIR / "model_comparison.png")

    best_pred = predictions[best_name]
    save_confusion_matrix(
        y_test,
        best_pred,
        f"Confusion matrix: {best_name} on Olivetti test set",
        RESULTS_DIR / "confusion_matrix_best_model.png",
    )
    report = classification_report(
        y_test,
        best_pred,
        labels=list(range(40)),
        target_names=[f"Person {i + 1}" for i in range(40)],
        zero_division=0,
    )
    (RESULTS_DIR / "classification_report_best_model.txt").write_text(
        f"Best model selected by validation macro F1: {best_name}\n\n{report}",
        encoding="utf-8",
    )

    # Error analysis for the selected model.
    errors = []
    confused_pairs = Counter()
    for actual, predicted in zip(y_test, best_pred):
        if actual != predicted:
            confused_pairs[(int(actual) + 1, int(predicted) + 1)] += 1
            errors.append(
                {"actual_person": int(actual) + 1, "predicted_person": int(predicted) + 1}
            )
    pd.DataFrame(errors, columns=["actual_person", "predicted_person"]).to_csv(
        RESULTS_DIR / "best_model_errors.csv", index=False
    )

    final_scaler, final_pca, final_model = fitted_for_test[best_name]
    pipeline = Pipeline(
        [("scaler", final_scaler), ("pca", final_pca), ("classifier", final_model)]
    )
    joblib.dump(
        {
            "pipeline": pipeline,
            "model_name": best_name,
            "labels": [f"Person {i + 1}" for i in range(40)],
            "image_shape": (64, 64),
        },
        MODELS_DIR / "best_olivetti_model.joblib",
    )

    summary = {
        "dataset": "Olivetti Faces",
        "images": int(len(y)),
        "people": int(len(np.unique(y))),
        "image_shape": [64, 64],
        "split": {
            "train": int(len(y_train)),
            "validation": int(len(y_val)),
            "test": int(len(y_test)),
        },
        "pca_components": PCA_COMPONENTS,
        "pca_explained_variance_percent": variance_100,
        "best_model_by_validation": best_name,
        "best_model_test_metrics": {
            "accuracy": float(best_row["test_accuracy"]),
            "precision_macro": float(best_row["test_precision_macro"]),
            "recall_macro": float(best_row["test_recall_macro"]),
            "f1_macro": float(best_row["test_f1_macro"]),
            "errors": int(best_row["test_errors"]),
        },
        "most_confused_pairs": [
            {"actual": a, "predicted": p, "count": c}
            for (a, p), c in confused_pairs.most_common(10)
        ],
        "results": results.to_dict(orient="records"),
    }
    return summary


def run_lfw(best_params_by_model: dict | None = None) -> dict:
    """Secondary, harder LFW experiment using the same PCA idea.

    People with at least 20 images are kept so a stratified split is possible.
    The seven model types are trained with their Olivetti-selected settings
    where those settings can be reconstructed safely; otherwise sensible
    defaults are used.  This keeps LFW as a transfer/robustness check rather
    than a second large tuning exercise.
    """
    print("Trying LFW download/experiment...")
    socket.setdefaulttimeout(180)
    data = fetch_lfw_people(min_faces_per_person=20, resize=0.5, color=False)
    X, y = data.data.astype(np.float32), data.target.astype(int)
    names = list(data.target_names)
    # Scale pixels to 0-1 like the Olivetti images.
    if X.max() > 1.5:
        X = X / 255.0
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )
    n_components = int(min(100, len(X_train) - len(np.unique(y)), X.shape[1]))
    scaler = StandardScaler()
    pca = PCA(n_components=n_components, whiten=True, random_state=RANDOM_STATE)
    X_train_pca = pca.fit_transform(scaler.fit_transform(X_train))
    X_test_pca = pca.transform(scaler.transform(X_test))

    defaults = {
        "KNN": KNeighborsClassifier(n_neighbors=3, weights="distance"),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=20, random_state=RANDOM_STATE),
        "Logistic Regression": LogisticRegression(C=1, max_iter=1000),
        "SVM": SVC(C=10, gamma="scale", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "ANN (MLP)": MLPClassifier(
            hidden_layer_sizes=(150,), alpha=0.001, max_iter=600, random_state=RANDOM_STATE
        ),
    }
    rows = []
    for name, model in defaults.items():
        print(f"LFW training {name}...")
        model.fit(X_train_pca, y_train)
        pred = model.predict(X_test_pca)
        metrics = metric_dict(y_test, pred)
        rows.append({"model": name, **metrics, "errors": int(np.sum(pred != y_test))})
        print(f"  LFW {name}: accuracy={metrics['accuracy']:.3f}, F1={metrics['f1_macro']:.3f}")
    results = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
    results.to_csv(RESULTS_DIR / "lfw_model_results.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ordered = results.sort_values("f1_macro")
    ax.barh(ordered["model"], ordered["accuracy"] * 100, color=NAVY, alpha=0.9, label="Accuracy")
    ax.barh(ordered["model"], ordered["f1_macro"] * 100, color=TEAL, alpha=0.75, label="Macro F1")
    ax.set_xlabel("LFW test score (%)")
    ax.set_title("LFW secondary experiment: model comparison", weight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "lfw_model_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    return {
        "status": "completed",
        "dataset": "Labeled Faces in the Wild (LFW)",
        "people_with_at_least_20_images": int(len(names)),
        "images_used": int(len(y)),
        "image_shape": list(data.images.shape[1:]),
        "split": {"train": int(len(y_train)), "test": int(len(y_test))},
        "pca_components": n_components,
        "pca_explained_variance_percent": float(
            np.sum(pca.explained_variance_ratio_) * 100
        ),
        "best_model": str(results.iloc[0]["model"]),
        "results": results.to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-lfw", action="store_true", help="Only run Olivetti")
    args = parser.parse_args()

    summary = {"olivetti": run_olivetti()}
    if args.skip_lfw:
        summary["lfw"] = {"status": "skipped_by_user"}
    else:
        try:
            summary["lfw"] = run_lfw()
        except Exception as exc:  # Record honestly; never invent LFW numbers.
            summary["lfw"] = {
                "status": "not_completed",
                "reason": f"{type(exc).__name__}: {exc}",
            }
            print(f"LFW not completed: {summary['lfw']['reason']}")

    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\nDone. Results saved in:", RESULTS_DIR)
    print("Best Olivetti model:", summary["olivetti"]["best_model_by_validation"])
    print("LFW status:", summary["lfw"]["status"])


if __name__ == "__main__":
    main()
