"""Latih dan bandingkan ANN, SVM, dan Random Forest pada MNIST. Jalankan: python train.py"""
import time
import joblib
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

N_SAMPEL = 10_000  # ubah ke 70_000 untuk data penuh (jauh lebih lama)
SEED = 42

print("Mengunduh MNIST...")
X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
y = y.astype(int)
if N_SAMPEL < len(X):
    X, _, y, _ = train_test_split(X, y, train_size=N_SAMPEL, stratify=y, random_state=SEED)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

kandidat = {
    "ANN": (MLPClassifier(max_iter=60, early_stopping=True, random_state=SEED),
            {"model__hidden_layer_sizes": [(128, 64), (256, 128, 64)],
             "model__alpha": [1e-4, 1e-3]}),
    "SVM": (SVC(), {"model__C": [1, 10], "model__gamma": ["scale"]}),
    "Random Forest": (RandomForestClassifier(random_state=SEED),
                      {"model__n_estimators": [100, 200], "model__max_depth": [None, 20]}),
}
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
models, hasil, cm = {}, [], {}

for nama, (est, grid) in kandidat.items():
    print(f"Tuning {nama}...")
    mulai = time.time()
    gs = GridSearchCV(Pipeline([("skala", MinMaxScaler()), ("model", est)]),
                      grid, cv=cv, scoring="accuracy", n_jobs=-1)
    gs.fit(X_train, y_train)
    pred = gs.predict(X_test)
    models[nama] = gs.best_estimator_
    cm[nama] = confusion_matrix(y_test, pred)
    hasil.append({
        "Model": nama,
        "Akurasi CV": gs.best_score_,
        "Akurasi Uji": accuracy_score(y_test, pred),
        "Presisi": precision_score(y_test, pred, average="macro"),
        "Recall": recall_score(y_test, pred, average="macro"),
        "F1": f1_score(y_test, pred, average="macro"),
        "Waktu (detik)": round(time.time() - mulai, 1),
        "Parameter Terbaik": str({k.replace("model__", ""): v for k, v in gs.best_params_.items()}),
    })
    print(hasil[-1])

ann = models["ANN"].named_steps["model"]
contoh = np.random.RandomState(SEED).choice(len(X_test), 200, replace=False)
joblib.dump({
    "models": models, "hasil": hasil, "cm": cm,
    "loss": ann.loss_curve_, "validasi": ann.validation_scores_,
    "arsitektur": [784, *ann.hidden_layer_sizes, 10],
    "distribusi": np.bincount(y), "n_latih": len(X_train), "n_uji": len(X_test),
    "rata_rata": np.array([X[y == d].mean(axis=0) for d in range(10)]),
    "X_contoh": X_test[contoh].astype(np.uint8), "y_contoh": y_test[contoh],
}, "model.joblib", compress=3)
print("Selesai. Model disimpan ke model.joblib. Lanjutkan: streamlit run app.py")
