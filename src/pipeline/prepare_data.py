"""Langkah 1 - Validasi gambar, buang duplikat, lalu split train/val/test (stratified).

Jalankan:  pdm run prepare   (python -m src.pipeline.prepare_data)
Hasil   :  data/split/{train,val,test}/<kelas>/*.jpg  +  reports/dataset_summary.csv
"""
import hashlib
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from src.utils import config as C

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_SIDE = 512  # perkecil gambar besar agar training lebih cepat


def load_rgb(path):
    """Kembalikan gambar RGB atau None bila file rusak / bukan gambar."""
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            rgb.load()
            return rgb
    except Exception:
        return None


def collect_valid_files():
    """Kumpulkan file valid, tanpa duplikat persis (md5), tanpa file rusak."""
    rows, report, seen = [], [], set()
    for cls in C.CLASSES:
        folder = C.RAW_DIR / cls
        if not folder.is_dir():
            ada = sorted(p.name for p in C.RAW_DIR.iterdir() if p.is_dir()) if C.RAW_DIR.is_dir() else []
            raise SystemExit(f"Folder kelas tidak ditemukan: {folder}\nFolder yang ada: {ada[:15]}")
        files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTS)
        corrupt = dup = kept = 0
        for p in files:
            digest = hashlib.md5(p.read_bytes()).hexdigest()
            if digest in seen:
                dup += 1
                continue
            if load_rgb(p) is None:
                corrupt += 1
                continue
            seen.add(digest)
            rows.append({"path": str(p), "label": cls})
            kept += 1
        report.append({"class": cls, "raw": len(files), "corrupt": corrupt, "duplicate": dup, "kept": kept})
    return pd.DataFrame(rows), pd.DataFrame(report)


def save_split(name, part):
    for i, (path, label) in enumerate(zip(part["path"], part["label"])):
        im = load_rgb(path)
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        dest = C.SPLIT_DIR / name / label
        dest.mkdir(parents=True, exist_ok=True)
        im.save(dest / f"{label}_{name}_{i:05d}.jpg", quality=95)


def main():
    C.REPORT_DIR.mkdir(exist_ok=True)
    df, clean_report = collect_valid_files()
    print("=== Pembersihan data ===")
    print(clean_report.to_string(index=False))
    if C.BALANCE:
        n_min = df["label"].value_counts().min()
        df = df.groupby("label").sample(n=n_min, random_state=C.SEED)
        print(f"\nBalance: tiap kelas diambil {n_min} gambar (mengikuti kelas paling sedikit)")
    total = len(df)
    print(f"\nTotal gambar valid: {total}")
    if total < C.MIN_TOTAL_IMAGES:
        print(f"PERINGATAN: kurang dari {C.MIN_TOTAL_IMAGES} foto. Tambah kelas atau cek folder sumber.")

    r_train, r_val, r_test = C.SPLIT_RATIO
    train_df, temp_df = train_test_split(
        df, test_size=1 - r_train, stratify=df["label"], random_state=C.SEED)
    val_df, test_df = train_test_split(
        temp_df, test_size=r_test / (r_val + r_test), stratify=temp_df["label"], random_state=C.SEED)

    if C.SPLIT_DIR.exists():
        shutil.rmtree(C.SPLIT_DIR)
    for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        save_split(name, part)

    summary = pd.DataFrame({
        "train": train_df["label"].value_counts(),
        "val": val_df["label"].value_counts(),
        "test": test_df["label"].value_counts(),
    }).reindex(C.CLASSES).fillna(0).astype(int)
    summary["total"] = summary.sum(axis=1)
    summary.index.name = "class"
    summary.to_csv(C.REPORT_DIR / "dataset_summary.csv")
    print("\n=== Jumlah gambar per kelas dan split ===")
    print(summary.to_string())
    print(f"\nRasio kelas terbesar : terkecil = {summary['total'].max() / summary['total'].min():.2f} : 1")

    ax = summary[["train", "val", "test"]].plot(kind="bar", stacked=True, figsize=(9, 4))
    ax.set_ylabel("Jumlah gambar")
    ax.set_title("Distribusi kelas per split")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(C.REPORT_DIR / "class_distribution.png", dpi=150)
    print("Selesai. Lanjut: pdm run augment")


if __name__ == "__main__":
    main()
