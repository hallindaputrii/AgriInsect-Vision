"""Gambar ulang Grad-CAM saja. Model hanya dibaca; CSV metrik tidak ditulis ulang.

Jalankan:  pdm run python -m src.pipeline.redraw_gradcam
"""
import pandas as pd
from tensorflow import keras

from src.pipeline.evaluate import load_test, plot_gradcam_errors, plot_gradcam_per_class
from src.utils import config as C
from src.utils import model_utils  # noqa: F401

ds, files, y_true = load_test()
for kind in ("cnn", "resnet50"):
    model = keras.models.load_model(C.model_path(kind))
    y_pred = model.predict(ds, verbose=0).argmax(axis=1)
    plot_gradcam_errors(model, pd.read_csv(C.REPORT_DIR / f"errors_{kind}.csv"), kind)
    plot_gradcam_per_class(model, files, y_true, y_pred, kind)
    print("Selesai:", kind)
