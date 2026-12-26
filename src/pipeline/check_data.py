"""Cek jumlah gambar per kelas di data/split (train, val, test).

Jalankan:  pdm run check
Tiap kelas harus sama banyak (balance). Total test sebaiknya sama dengan yang dipakai saat evaluasi.
"""
import pandas as pd

from src.utils import config as C

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def hitung(split):
    folder = C.SPLIT_DIR / split
    return {c: sum(1 for p in (folder / c).glob("*") if p.suffix.lower() in EXTS) if (folder / c).is_dir() else 0
            for c in C.CLASSES}


def main():
    if not C.SPLIT_DIR.is_dir():
        print(f"Folder {C.SPLIT_DIR} belum ada. Jalankan: pdm run prepare")
        return
    df = pd.DataFrame({s: hitung(s) for s in ("train", "val", "test")})
    df["total"] = df.sum(axis=1)
    df.loc["JUMLAH"] = df.sum()
    print(df.to_string())
    kelas = df.drop(index="JUMLAH")
    print()
    print("Balance :", "ya, semua kelas sama" if kelas["total"].nunique() == 1
          else f"BELUM, jumlah per kelas {kelas['total'].min()} sampai {kelas['total'].max()}")
    aug = C.TRAIN_AUG_DIR
    if aug.is_dir():
        n = sum(1 for p in aug.rglob("*") if p.suffix.lower() in EXTS)
        print(f"Train setelah augmentasi: {n} gambar")
    else:
        print("Train setelah augmentasi: belum ada (jalankan pdm run augment)")


if __name__ == "__main__":
    main()
