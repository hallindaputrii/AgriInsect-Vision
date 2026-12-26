"""Hitung gambar awal, split, dan augmentasi -> reports/data_journey.csv (hanya membaca data).

Jalankan:  pdm run python -m src.pipeline.ringkas_data
"""
import pandas as pd

from src.utils import config as C

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def hitung(folder):
    if not folder.is_dir():
        raise SystemExit(f"Folder tidak ditemukan: {folder}")
    return [p for p in folder.rglob("*") if p.suffix.lower() in EXTS]


rows = []
for cls in C.CLASSES:
    train = hitung(C.TRAIN_AUG_DIR / cls)
    aug = sum("_aug_" in p.name for p in train)
    rows.append({"Kelas": cls, "Gambar awal": len(hitung(C.RAW_DIR / cls)),
                 "Train asli": len(train) - aug, "Augmentasi": aug, "Train akhir": len(train),
                 "Val": len(hitung(C.SPLIT_DIR / "val" / cls)),
                 "Test": len(hitung(C.SPLIT_DIR / "test" / cls))})
df = pd.DataFrame(rows)
df.to_csv(C.REPORT_DIR / "data_journey.csv", index=False)
print(df.to_string(index=False))
