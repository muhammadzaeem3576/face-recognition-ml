# FaceRecog AI — Face Recognition using Supervised Machine Learning

**Course:** AIC354 — Machine Learning Fundamentals  
**University:** COMSATS University Islamabad  
**Student:** Muhammad Zaeem  
**Registration No.:** SP25-BDS-030  
**Instructor:** Ms. Naima Javed

A GUI-based supervised machine learning project that:

- compares seven classifiers on the Olivetti Faces benchmark;
- uses PCA (Eigenfaces) for dimensionality reduction;
- tunes hyperparameters with Grid Search cross-validation;
- evaluates models on a held-out test set;
- runs a harder secondary experiment on Labeled Faces in the Wild (LFW);
- lets a consenting user register their face live from camera at different
  angles, train a local model, and later be recognised by name.

## Quick start

Use Python 3.10 or newer.

```bash
cd face-recognition-ml-project
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

OpenCV is pinned to the 4.x line because OpenCV 5 removed
`cv2.CascadeClassifier` (Haar face detection) from the standard
`opencv-python` package. If you already installed OpenCV 5 and see
`module 'cv2' has no attribute 'CascadeClassifier'`, fix it with:

```bash
py -m pip install --force-reinstall "opencv-python>=4.8,<5"
```

Train the benchmark models. The first run downloads Olivetti Faces and LFW
through scikit-learn, so internet is needed the first time:

```bash
python train_models.py
```

To skip the larger LFW download:

```bash
python train_models.py --skip-lfw
```

Start the GUI:

```bash
python app.py
```

## How to register and recognise your face

1. Open **Register Face**.
2. Enter the person's name, for example `Muhammad Zaeem`.
3. Press **Start Registration**.
4. Look at the camera and slowly move your face:
   straight, left, right, up, down, and normal smile.
5. The app auto-captures about 50 cropped face images. You do not need to
   upload photos manually.
6. Repeat for at least one more consenting person if possible. Two or more
   registered people make the classifier and unknown-person check stronger.
7. When capture reaches 50/50, the camera turns off automatically and a
   **Train Registered Model** button appears below **Stop Camera** on the
   same Register Face page. Press it.
8. After training, press **Go to Live Recognition**, then
   **Start Recognition**.
9. Show your face to the camera. Your name and confidence appear on screen.
10. A face below the confidence/distance threshold is shown as
    **Unknown Person**.

You can also use **Upload Face Image** on the Live Recognition page.

### Camera tips

- Use good, even light on the face.
- Close other apps that may be using the camera.
- Allow camera permission for Python/Terminal if your operating system asks.
- Register and recognise in similar lighting for the best result.
- If recognition is weak, register again with slower angle movement and
  retrain. Registering more people also helps the model learn differences.

Registered face crops are saved only on this computer in
`registered_faces/<person name>/`. The trained local model is saved in
`models/registered_model.joblib`. Do not upload personal registered faces to a
public repository.

## Notebook

Open the executed notebook:

```bash
jupyter notebook Face_Recognition_Supervised_ML.ipynb
```

The notebook explains and runs data exploration, preprocessing, PCA /
Eigenfaces, the seven models, tuning, evaluation, error analysis, the LFW
secondary experiment, and the GUI registration idea.

## Method in short

- **Olivetti Faces:** 400 grayscale images, 40 people, 10 images per person.
- **Split:** exact stratified 280 train / 60 validation / 60 test
  (70% / 15% / 15%).
- **Preprocessing:** pixel scaling, standardisation fitted on training data
  only, and PCA fitted on training data only to avoid leakage.
- **PCA:** 100 Eigenface components.
- **Models:** KNN, Naive Bayes, Decision Tree, Logistic Regression, SVM,
  Random Forest, and ANN (MLP).
- **Tuning:** Grid Search with 5-fold stratified cross-validation on the
  training set.
- **Selection:** best model selected by validation macro F1.
- **Final test:** selected settings refitted on train + validation and
  evaluated once on the held-out test set.
- **Metrics:** accuracy, macro precision, macro recall, macro F1, confusion
  matrix, and error analysis.
- **LFW:** people with at least 20 images, 75% train / 25% test, same PCA
  idea, seven model types. LFW is harder because pose, lighting, background,
  age, and image quality vary much more.

Exact computed results are in `results/summary.json`,
`results/model_results.csv`, and `results/lfw_model_results.csv`. The GUI
Compare Models page loads those files; its numbers are not hard-coded.

## Project structure

```text
face-recognition-ml-project/
├── app.py                         # Professional dark desktop GUI
├── face_utils.py                  # Camera face detection + registered model
├── train_models.py                # Olivetti + LFW training/evaluation
├── Face_Recognition_Supervised_ML.ipynb
├── requirements.txt
├── README.md
├── results/                       # Metrics, charts, GUI screenshots
│   ├── summary.json
│   ├── model_results.csv
│   ├── lfw_model_results.csv
│   ├── model_comparison.png
│   ├── confusion_matrix_best_model.png
│   ├── sample_faces.png
│   ├── eigenfaces.png
│   └── pca_variance.png
├── models/
│   └── best_olivetti_model.joblib
├── registered_faces/              # Local GUI registrations (empty in zip)
├── report/                        # Final report Word + PDF
├── presentation/                  # Presentation PPTX
└── tests/
    └── test_registered_logic.py   # Non-camera registration logic test
```

## Tests

Syntax/import check:

```bash
python -m py_compile app.py face_utils.py train_models.py
```

Non-camera registered-model test using temporary Olivetti sample faces:

```bash
python tests/test_registered_logic.py
```

GUI smoke test on a computer with a display:

```bash
python app.py --smoke-test
```

## Ethics and limitations

Only public benchmark datasets and locally registered faces collected with
consent are used. This is an academic demonstration, not a high-security
access-control or surveillance system. Classical PCA + classifier methods are
sensitive to lighting, pose, occlusion, camera quality, and background.
Modern deep face-embedding systems are usually stronger for unrestricted
real-world recognition.
