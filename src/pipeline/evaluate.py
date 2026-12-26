"""Langkah 4 - Evaluasi di data test, error analysis, dan Grad-CAM.

Jalankan:  pdm run evaluate
Hasil di reports/: model_comparison.csv, classification_report_<m>.txt, confusion_<m>.png,
errors_<m>.csv, top_confusions_<m>.csv, role_errors_<m>.csv, misclassified_<m>.png,
gradcam_errors_<m>.png, gradcam_per_class_<m>.png
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tensorflow import keras

from src.utils import config as C
from src.utils import model_utils  # noqa: F401  (mendaftarkan layer kustom saat memuat model)
from src.utils.gradcam import make_gradcam, overlay_heatmap


def load_test():
    ds = keras.utils.image_dataset_from_directory(
        C.SPLIT_DIR / "test", label_mode="int", class_names=C.CLASSES,
        image_size=C.IMG_SIZE, batch_size=C.BATCH_SIZE, shuffle=False)
    files = list(ds.file_paths)
    y_true = np.concatenate([y.numpy() for _, y in ds])
    return ds.prefetch(2), files, y_true


def load_array(path):
    return keras.utils.img_to_array(keras.utils.load_img(path, target_size=C.IMG_SIZE))


def plot_confusion(cm, kind):
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.5))
    norm = cm / cm.sum(axis=1, keepdims=True)
    for a, data, title, fmt in ((ax[0], cm, "Jumlah", "d"), (ax[1], norm, "Proporsi per kelas asli", ".2f")):
        im = a.imshow(data, cmap="Blues")
        a.set_xticks(range(C.NUM_CLASSES), C.CLASSES, rotation=45, ha="right")
        a.set_yticks(range(C.NUM_CLASSES), C.CLASSES)
        a.set_xlabel("Prediksi")
        a.set_ylabel("Kelas asli")
        a.set_title(f"Confusion matrix ({title}) - {C.MODEL_LABELS[kind]}")
        for i in range(C.NUM_CLASSES):
            for j in range(C.NUM_CLASSES):
                v = data[i, j]
                a.text(j, i, format(v, fmt), ha="center", va="center", fontsize=8,
                       color="white" if v > data.max() / 2 else "black")
        fig.colorbar(im, ax=a, fraction=0.046)
    plt.tight_layout()
    plt.savefig(C.REPORT_DIR / f"confusion_{kind}.png", dpi=150)
    plt.close(fig)


def error_tables(kind, files, y_true, probs):
    y_pred = probs.argmax(axis=1)
    df = pd.DataFrame({
        "file": files,
        "true": [C.CLASSES[i] for i in y_true],
        "pred": [C.CLASSES[i] for i in y_pred],
        "confidence": probs.max(axis=1).round(4),
    })
    df["true_role"] = df["true"].map(C.ROLES)
    df["pred_role"] = df["pred"].map(C.ROLES)
    err = df[df["true"] != df["pred"]].copy()
    err["same_role"] = err["true_role"] == err["pred_role"]
    err = err.sort_values("confidence", ascending=False)
    err.to_csv(C.REPORT_DIR / f"errors_{kind}.csv", index=False)

    top = (err.groupby(["true", "pred"]).size().reset_index(name="count")
           .sort_values("count", ascending=False))
    top.to_csv(C.REPORT_DIR / f"top_confusions_{kind}.csv", index=False)

    role = pd.DataFrame({
        "jenis_kesalahan": ["Tertukar dalam peran yang sama", "Tertukar antar peran"],
        "jumlah": [int(err["same_role"].sum()), int((~err["same_role"]).sum())],
    })
    role.to_csv(C.REPORT_DIR / f"role_errors_{kind}.csv", index=False)
    return err, top, role


def plot_misclassified(err, kind, n=12):
    rows = err.head(n)
    if rows.empty:
        return
    cols = 4
    nrows = int(np.ceil(len(rows) / cols))
    fig, ax = plt.subplots(nrows, cols, figsize=(3.4 * cols, 3.4 * nrows), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for a, (_, r) in zip(ax.ravel(), rows.iterrows()):
        a.imshow(load_array(r["file"]).astype("uint8"))
        a.set_title(f"Asli: {r['true']}\nPrediksi: {r['pred']} ({r['confidence']:.2f})",
                    fontsize=9, color="#A63D40")
    fig.suptitle(f"Salah klasifikasi dengan keyakinan tertinggi - {C.MODEL_LABELS[kind]}")
    plt.tight_layout()
    plt.savefig(C.REPORT_DIR / f"misclassified_{kind}.png", dpi=130)
    plt.close(fig)


def plot_gradcam_errors(model, err, kind, n=5):
    rows = err.head(n)
    if rows.empty:
        return
    # ukuran dan susunan sama dengan gambar prediksi benar (2 x 5)
    fig, ax = plt.subplots(2, 5, figsize=(16, 7.4), layout="constrained")
    for a in ax.ravel():
        a.axis("off")
    for i, (_, r) in enumerate(rows.iterrows()):
        arr = load_array(r["file"])
        cam, _, _ = make_gradcam(model, arr[None], class_index=C.CLASSES.index(r["pred"]))
        ax[0, i].imshow(arr.astype("uint8"))
        ax[0, i].set_title(f"Asli: {r['true']}", fontsize=11)
        ax[1, i].imshow(overlay_heatmap(arr.astype("uint8"), cam))
        ax[1, i].set_title(f"Prediksi: {r['pred']}", fontsize=11, color="#A63D40")
    fig.suptitle(f"Grad-CAM pada kesalahan - {C.MODEL_LABELS[kind]}", fontsize=14)
    plt.savefig(C.REPORT_DIR / f"gradcam_errors_{kind}.png", dpi=130)
    plt.close(fig)


def plot_gradcam_per_class(model, files, y_true, y_pred, kind):
    fig, ax = plt.subplots(2, 5, figsize=(16, 7.4), layout="constrained")
    for a in ax.ravel():
        a.axis("off")
    for c, a in zip(range(C.NUM_CLASSES), ax.ravel()):
        idx = np.where((y_true == c) & (y_pred == c))[0]
        if len(idx) == 0:
            continue
        arr = load_array(files[idx[0]])
        cam, _, _ = make_gradcam(model, arr[None], class_index=c)
        a.imshow(overlay_heatmap(arr.astype("uint8"), cam))
        a.set_title(C.CLASSES[c], fontsize=11)
    fig.suptitle(f"Grad-CAM pada prediksi benar - {C.MODEL_LABELS[kind]}", fontsize=14)
    plt.savefig(C.REPORT_DIR / f"gradcam_per_class_{kind}.png", dpi=130)
    plt.close(fig)


def evaluate_model(kind, ds, files, y_true):
    path = C.model_path(kind)
    if not path.exists():
        print(f"Model {kind} belum ada ({path}), dilewati.")
        return None
    print(f"\n=== Evaluasi {C.MODEL_LABELS[kind]} ===")
    model = keras.models.load_model(path)
    t0 = time.perf_counter()
    probs = model.predict(ds, verbose=0)
    ms = (time.perf_counter() - t0) / len(y_true) * 1000
    y_pred = probs.argmax(axis=1)

    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=C.CLASSES, digits=4)
    print(report)
    (C.REPORT_DIR / f"classification_report_{kind}.txt").write_text(report)
    plot_confusion(confusion_matrix(y_true, y_pred), kind)

    err, top, role = error_tables(kind, files, y_true, probs)
    print(f"Jumlah salah: {len(err)} dari {len(y_true)}")
    print("Pasangan paling sering tertukar:\n", top.head(5).to_string(index=False))
    print(role.to_string(index=False))
    plot_misclassified(err, kind)
    plot_gradcam_errors(model, err, kind)
    plot_gradcam_per_class(model, files, y_true, y_pred, kind)

    diag_path = C.REPORT_DIR / f"diagnosis_{kind}.json"
    diag = json.loads(diag_path.read_text()) if diag_path.exists() else {}
    return {
        "model": C.MODEL_LABELS[kind],
        "test_accuracy": round(acc, 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "weighted_f1": round(f1_score(y_true, y_pred, average="weighted"), 4),
        "train_acc_best_epoch": diag.get("train_acc"),
        "val_acc_best_epoch": diag.get("val_acc"),
        "train_val_gap": diag.get("gap"),
        "diagnosis": diag.get("verdict"),
        "parameters": int(model.count_params()),
        "ms_per_image": round(ms, 1),
    }


def main():
    C.REPORT_DIR.mkdir(exist_ok=True)
    ds, files, y_true = load_test()
    print(f"Data test: {len(y_true)} gambar")
    rows = [r for r in (evaluate_model(k, ds, files, y_true) for k in ("cnn", "resnet50")) if r]
    if rows:
        table = pd.DataFrame(rows)
        table.to_csv(C.REPORT_DIR / "model_comparison.csv", index=False)
        print("\n=== Perbandingan model ===")
        print(table.drop(columns=["diagnosis"]).to_string(index=False))
    print("\nSelesai. Lanjut: pdm run app")


if __name__ == "__main__":
    main()
