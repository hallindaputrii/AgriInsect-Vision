"""Isi akurasi train/validasi yang kosong. Model tersimpan hanya dibaca, tidak dilatih.

Jalankan:  pdm run python -m src.pipeline.isi_gap
"""
import json

import pandas as pd
from tensorflow import keras

from src.utils import config as C
from src.utils import model_utils  # noqa: F401

path = C.REPORT_DIR / "model_comparison.csv"
table = pd.read_csv(path)


def akurasi(model, split):
    ds = keras.utils.image_dataset_from_directory(
        C.SPLIT_DIR / split, label_mode="int", class_names=C.CLASSES,
        image_size=C.IMG_SIZE, batch_size=C.BATCH_SIZE, shuffle=False)
    benar = total = 0
    for x, y in ds:
        pred = model.predict_on_batch(x).argmax(axis=1)
        benar += int((pred == y.numpy()).sum())
        total += len(pred)
    return round(benar / total, 4)


for kind, nama in C.MODEL_LABELS.items():
    model = keras.models.load_model(C.model_path(kind))
    tr, val = akurasi(model, "train"), akurasi(model, "val")
    hasil = {"train_acc": tr, "val_acc": val, "gap": round(tr - val, 4)}
    diag = C.REPORT_DIR / f"diagnosis_{kind}.json"
    if not diag.exists():
        diag.write_text(json.dumps(hasil))
    for kolom, nilai in zip(("train_acc_best_epoch", "val_acc_best_epoch", "train_val_gap"), hasil.values()):
        table.loc[table["model"] == nama, kolom] = nilai
    print(nama, hasil)
table.to_csv(path, index=False)
