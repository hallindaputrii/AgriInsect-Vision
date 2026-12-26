"""Langkah 3 - Latih CNN Baseline dan ResNet50.

Jalankan:  pdm run train              (kedua model)
           pdm run train --model cnn  (atau resnet50)
Hasil   :  model/<model>/<model>.keras, reports/history_<model>.{png,json}, reports/diagnosis_<model>.json
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

from src.utils import config as C
from src.utils import model_utils as M

AUTOTUNE = tf.data.AUTOTUNE


def load_split(directory, shuffle):
    ds = keras.utils.image_dataset_from_directory(
        directory, labels="inferred", label_mode="categorical",
        class_names=C.CLASSES, image_size=C.IMG_SIZE,
        batch_size=C.BATCH_SIZE, shuffle=shuffle, seed=C.SEED)
    return ds.prefetch(AUTOTUNE)


def add_online_augmentation(ds):
    """Augmentasi ringan saat training CNN. Gambar disimpan di memori (cache) supaya GPU tidak menunggu."""
    aug = keras.Sequential([
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomTranslation(0.1, 0.1),
    ])
    return (ds.map(lambda x, y: (tf.cast(x, tf.uint8), y))
              .cache()
              .shuffle(100)
              .map(lambda x, y: (aug(tf.cast(x, tf.float32), training=True), y),
                   num_parallel_calls=AUTOTUNE)
              .prefetch(AUTOTUNE))


def make_callbacks(weights_path):
    return [
        keras.callbacks.ModelCheckpoint(
            weights_path, monitor="val_loss", save_best_only=True, save_weights_only=True),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=12),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6),
    ]


def fit_phase(model, train_ds, val_ds, epochs, lr, tag):
    """Satu fase training; bobot terbaik (val_loss) dimuat kembali di akhir fase."""
    M.compile_model(model, lr)
    weights_path = C.MODEL_DIR / f"_best_{tag}.weights.h5"
    h = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                  callbacks=make_callbacks(weights_path), shuffle=False)
    model.load_weights(weights_path)
    weights_path.unlink(missing_ok=True)
    return h.history


def merge(*histories):
    out = {}
    for h in histories:
        for k, v in h.items():
            out.setdefault(k, []).extend(v)
    return out


def plot_history(hist, kind, finetune_start=None):
    ep = range(1, len(hist["loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, key, title in ((ax[0], "accuracy", "Akurasi"), (ax[1], "loss", "Loss")):
        a.plot(ep, hist[key], label="Train")
        a.plot(ep, hist[f"val_{key}"], label="Validasi")
        if finetune_start:
            a.axvline(finetune_start + 0.5, color="gray", linestyle="--", label="Mulai fine-tuning")
        a.set_title(f"{title} - {C.MODEL_LABELS[kind]}")
        a.set_xlabel("Epoch")
        a.legend()
    plt.tight_layout()
    plt.savefig(C.REPORT_DIR / f"history_{kind}.png", dpi=150)
    plt.close(fig)


def diagnose(hist):
    """Penilaian kasar over/underfitting dari epoch dengan val_loss terbaik."""
    best = min(range(len(hist["val_loss"])), key=hist["val_loss"].__getitem__)
    tr, va = hist["accuracy"][best], hist["val_accuracy"][best]
    gap = tr - va
    if va < 0.70 and tr < 0.75:
        verdict = "Indikasi UNDERFITTING: akurasi train dan validasi sama-sama rendah."
    elif gap > 0.10:
        verdict = "Indikasi OVERFITTING: akurasi train jauh di atas validasi."
    else:
        verdict = "Fit baik: selisih train-validasi kecil dan akurasi memadai."
    return {"best_epoch": best + 1, "train_acc": round(tr, 4), "val_acc": round(va, 4),
            "gap": round(gap, 4), "verdict": verdict}


def load_data(kind):
    """Data train (hasil augmentasi) dan validasi untuk model `kind`."""
    train_ds = load_split(C.TRAIN_AUG_DIR, shuffle=True)
    val_ds = load_split(C.SPLIT_DIR / "val", shuffle=False)
    if kind == "cnn":
        train_ds = add_online_augmentation(train_ds)
    return train_ds, val_ds


def save_outputs(model, hist, kind, finetune_start=None):
    """Simpan model, kurva training, riwayat, dan diagnosis fit."""
    C.REPORT_DIR.mkdir(exist_ok=True)
    # SGD tanpa momentum = tidak ada slot optimizer, sehingga file model hanya berisi bobot inferensi.
    model.compile(optimizer=keras.optimizers.SGD(), loss="categorical_crossentropy", metrics=["accuracy"])
    path = C.model_path(kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    plot_history(hist, kind, finetune_start)
    hist_clean = {k: [float(x) for x in v] for k, v in hist.items()}
    (C.REPORT_DIR / f"history_{kind}.json").write_text(json.dumps(hist_clean))
    diag = diagnose(hist)
    (C.REPORT_DIR / f"diagnosis_{kind}.json").write_text(json.dumps(diag, indent=2))
    print(f"\nDiagnosis {C.MODEL_LABELS[kind]}: {diag}")
    return diag


def train_one(kind):
    print(f"\n{'=' * 60}\nMelatih {C.MODEL_LABELS[kind]}\n{'=' * 60}")
    train_ds, val_ds = load_data(kind)
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model = M.build_model(kind)
    model.summary()

    finetune_start = None
    if kind == "cnn":
        hist = fit_phase(model, train_ds, val_ds, C.EPOCHS_CNN, 1e-3, kind)
    else:
        h1 = fit_phase(model, train_ds, val_ds, C.EPOCHS_HEAD, 1e-3, f"{kind}_head")
        finetune_start = len(h1["loss"])
        M.unfreeze_top(model)
        h2 = fit_phase(model, train_ds, val_ds, C.EPOCHS_FINETUNE, 1e-5, f"{kind}_ft")
        hist = merge(h1, h2)

    save_outputs(model, hist, kind, finetune_start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["cnn", "resnet50", "all"], default="all")
    args = parser.parse_args()
    keras.utils.set_random_seed(C.SEED)
    C.REPORT_DIR.mkdir(exist_ok=True)
    for k in (["cnn", "resnet50"] if args.model == "all" else [args.model]):
        train_one(k)
    print("\nSelesai. Lanjut: pdm run evaluate")
