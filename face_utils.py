"""Shared face-processing helpers for the GUI.

The registered-user recogniser is deliberately separate from the Olivetti
benchmark experiment.  Registered faces stay on the user's own computer in
``registered_faces/<person name>/`` and are only used after the user presses
Train Registered Model in the GUI.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent
REGISTERED_DIR = BASE_DIR / "registered_faces"
MODEL_PATH = BASE_DIR / "models" / "registered_model.joblib"
IMAGE_SIZE = (64, 64)
UNKNOWN_THRESHOLD = 0.60


def safe_person_name(name: str) -> str:
    """Return a folder-safe display name while keeping normal spaces."""
    cleaned = re.sub(r"[^A-Za-z0-9 _-]", "", name).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        raise ValueError("Please enter a valid name.")
    return cleaned


def get_face_cascade():
    if not hasattr(cv2, "CascadeClassifier"):
        raise RuntimeError(
            "OpenCV 5 removed CascadeClassifier from opencv-python. "
            "Install the OpenCV 4.x line: "
            'py -m pip install --force-reinstall "opencv-python>=4.8,<5"'
        )
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        raise RuntimeError(f"Could not load OpenCV face cascade: {cascade_path}")
    return cascade


def detect_largest_face(frame_bgr: np.ndarray, cascade=None):
    """Detect the largest frontal face.

    Returns ``(x, y, w, h, gray_face_64x64)`` or ``None``.
    """
    if frame_bgr is None:
        return None
    cascade = cascade or get_face_cascade()
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.equalizeHist(gray)
    faces = cascade.detectMultiScale(
        gray_eq, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    # Add a small margin so forehead/chin are not cut too tightly.
    margin_x, margin_y = int(w * 0.08), int(h * 0.08)
    x1, y1 = max(0, x - margin_x), max(0, y - margin_y)
    x2 = min(gray.shape[1], x + w + margin_x)
    y2 = min(gray.shape[0], y + h + margin_y)
    face = gray[y1:y2, x1:x2]
    face = cv2.resize(face, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    face = cv2.equalizeHist(face)
    return int(x), int(y), int(w), int(h), face


def face_to_features(face_gray: np.ndarray) -> np.ndarray:
    """Convert a 64x64 grayscale face to a normalised feature row."""
    face = cv2.resize(face_gray, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return (face.astype(np.float32) / 255.0).reshape(1, -1)


def load_registered_dataset(registered_dir: Path = REGISTERED_DIR):
    """Load registered face crops. Returns X, y(labels), counts dict."""
    X, y, counts = [], [], {}
    if not registered_dir.exists():
        return np.empty((0, 64 * 64)), np.array([]), counts
    for person_dir in sorted(p for p in registered_dir.iterdir() if p.is_dir()):
        images = []
        for path in sorted(person_dir.glob("*.png")) + sorted(person_dir.glob("*.jpg")):
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is not None:
                images.append(face_to_features(image)[0])
        if images:
            counts[person_dir.name] = len(images)
            X.extend(images)
            y.extend([person_dir.name] * len(images))
    return np.asarray(X, dtype=np.float32), np.asarray(y), counts


def train_registered_model(
    registered_dir: Path = REGISTERED_DIR, model_path: Path = MODEL_PATH
) -> dict:
    """Train and save the registered-user model.

    Two or more people: StandardScaler + PCA + SVM.
    One person: a PCA template-distance model, because a normal classifier
    needs at least two classes.  The distance threshold is learned from the
    spread of that person's own registration samples.
    """
    X, y, counts = load_registered_dataset(registered_dir)
    if len(X) < 5:
        raise ValueError(
            "Register at least 5 face samples first. 30-50 samples is recommended."
        )
    labels = sorted(set(y.tolist()))
    n_components = int(max(2, min(50, len(X) - len(labels), X.shape[1])))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=n_components, whiten=True, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    bundle = {
        "labels": labels,
        "counts": counts,
        "scaler": scaler,
        "pca": pca,
        "image_size": IMAGE_SIZE,
        "unknown_threshold": UNKNOWN_THRESHOLD,
    }
    if len(labels) >= 2:
        classifier = SVC(C=10, gamma="scale", random_state=42)
        classifier.fit(X_pca, y)
        bundle.update({"kind": "svm", "classifier": classifier})
        # Also store class centres for an extra unknown-person distance check.
        bundle["centres"] = {
            label: X_pca[y == label].mean(axis=0) for label in labels
        }
        distances = []
        for row, label in zip(X_pca, y):
            distances.append(np.linalg.norm(row - bundle["centres"][label]))
        bundle["distance_threshold"] = float(
            max(np.percentile(distances, 95) * 1.6, np.mean(distances) + 3 * np.std(distances))
        )
    else:
        centre = X_pca.mean(axis=0)
        distances = np.linalg.norm(X_pca - centre, axis=1)
        threshold = float(
            max(np.percentile(distances, 95) * 1.5, np.mean(distances) + 3 * np.std(distances))
        )
        bundle.update(
            {"kind": "template", "centre": centre, "distance_threshold": threshold}
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    summary = {
        "people": labels,
        "counts": counts,
        "total_samples": int(len(X)),
        "pca_components": n_components,
        "model_kind": bundle["kind"],
        "model_path": str(model_path),
    }
    (model_path.parent / "registered_model_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def predict_registered_face(face_gray: np.ndarray, model_path: Path = MODEL_PATH) -> dict:
    """Predict a registered person from a 64x64 grayscale face crop."""
    if not model_path.exists():
        raise FileNotFoundError(
            "No registered model found. Register a face and press Train Registered Model."
        )
    bundle = joblib.load(model_path)
    features = face_to_features(face_gray)
    projected = bundle["pca"].transform(bundle["scaler"].transform(features))

    if bundle["kind"] == "template":
        label = bundle["labels"][0]
        distance = float(np.linalg.norm(projected[0] - bundle["centre"]))
        threshold = float(bundle["distance_threshold"])
        # Convert distance to an easy-to-read confidence-like score.
        confidence = float(np.clip(1.0 - distance / (2.0 * threshold), 0.0, 0.99))
        is_unknown = distance > threshold
        return {
            "name": "Unknown Person" if is_unknown else label,
            "predicted_label": label,
            "confidence": confidence,
            "distance": distance,
            "is_unknown": bool(is_unknown),
        }

    classifier = bundle["classifier"]
    # Use the SVM decision margins for a confidence-like score.  This avoids
    # unstable probability calibration on small registered-user datasets.
    label = str(classifier.predict(projected)[0])
    scores = np.asarray(classifier.decision_function(projected), dtype=float)
    if scores.ndim == 1:
        scores = np.array([-scores[0], scores[0]])
    else:
        scores = scores[0]
    # For binary SVM, decision_function has one score; map it to two classes.
    if len(scores) != len(classifier.classes_):
        scores = np.array([-scores[0], scores[0]])
    shifted = scores - np.max(scores)
    probabilities = np.exp(shifted) / np.sum(np.exp(shifted))
    best_index = int(np.where(classifier.classes_ == label)[0][0])
    confidence = float(probabilities[best_index])
    centre_distance = float(np.linalg.norm(projected[0] - bundle["centres"][label]))
    is_unknown = (
        confidence < bundle.get("unknown_threshold", UNKNOWN_THRESHOLD)
        or centre_distance > float(bundle["distance_threshold"])
    )
    order = np.argsort(probabilities)[::-1][:3]
    top3 = [
        (str(classifier.classes_[i]), float(probabilities[i])) for i in order
    ]
    return {
        "name": "Unknown Person" if is_unknown else label,
        "predicted_label": label,
        "confidence": confidence,
        "distance": centre_distance,
        "is_unknown": bool(is_unknown),
        "top3": top3,
    }
