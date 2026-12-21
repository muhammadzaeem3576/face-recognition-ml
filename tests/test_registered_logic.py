"""Non-camera test of registration training/recognition logic.

Uses Olivetti sample faces in a temporary folder only. No test faces are
saved into the shipped registered_faces folder.
Run: python tests/test_registered_logic.py
"""
import sys, tempfile
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.datasets import fetch_olivetti_faces
from face_utils import train_registered_model, predict_registered_face

data = fetch_olivetti_faces(shuffle=False)
images, y = data.images, data.target

def save_person(root, name, person, indexes):
    folder = root / name
    folder.mkdir(parents=True)
    for i, idx in enumerate(indexes):
        face = cv2.equalizeHist((images[idx] * 255).astype(np.uint8))
        cv2.imwrite(str(folder / f"face_{i+1:03d}.png"), face)

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp) / "registered_faces"
    model = Path(tmp) / "model.joblib"
    save_person(root, "Registered Person 1", 0, np.where(y == 0)[0][:8])
    save_person(root, "Registered Person 2", 1, np.where(y == 1)[0][:8])
    summary = train_registered_model(root, model)
    print("Two-person training:", summary)
    held = cv2.equalizeHist((images[np.where(y == 0)[0][8]] * 255).astype(np.uint8))
    result = predict_registered_face(held, model)
    print("Held-out Person 1 prediction:", result)
    assert result["name"] == "Registered Person 1", result
    unknown = cv2.equalizeHist((images[np.where(y == 5)[0][0]] * 255).astype(np.uint8))
    unknown_result = predict_registered_face(unknown, model)
    print("Unregistered person prediction:", unknown_result)
    assert unknown_result["is_unknown"], unknown_result

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp) / "registered_faces"
    model = Path(tmp) / "model.joblib"
    save_person(root, "Solo Registered User", 2, np.where(y == 2)[0][:8])
    summary = train_registered_model(root, model)
    print("One-person training:", summary)
    held = cv2.equalizeHist((images[np.where(y == 2)[0][8]] * 255).astype(np.uint8))
    result = predict_registered_face(held, model)
    print("Solo held-out prediction:", result)
    assert result["name"] == "Solo Registered User", result
print("Registered logic test passed")
