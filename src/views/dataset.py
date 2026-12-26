"""Halaman informasi dataset."""
import pandas as pd
import streamlit as st

from src.utils import config as C
from src.utils.ui import header, show_report_image, stat


def render():
    header("Dataset", "Dataset",
           "Sumber: 100 kinds of animals' dataset for recognition (ScienceDB). Diambil 10 kelas serangga "
           "yang berkaitan dengan lahan pertanian. Jumlah gambar tiap kelas berbeda (tidak diseimbangkan).")
    tabel = pd.DataFrame({
        "Kelas": C.CLASSES,
        "Nama": [C.ID_NAMES[c] for c in C.CLASSES],
        "Peran": [C.ROLES[c] for c in C.CLASSES],
    })
    path = C.REPORT_DIR / "dataset_summary.csv"
    if path.exists():
        ringkas = pd.read_csv(path).rename(columns={"class": "Kelas"})
        tabel = tabel.merge(ringkas, on="Kelas")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            stat("Total gambar", str(int(ringkas["total"].sum())))
        for col, nama in zip((c2, c3, c4), ("train", "val", "test")):
            with col:
                stat(nama, str(int(ringkas[nama].sum())), "data asli")
    _augmentasi()
    st.markdown("## Daftar kelas")
    st.dataframe(tabel, hide_index=True, width="stretch")
    st.markdown("## Sebaran gambar")
    show_report_image("class_distribution.png")


def _augmentasi():
    st.markdown("## Gambar awal dan augmentasi")
    path = C.REPORT_DIR / "data_journey.csv"
    if not path.exists():
        st.caption("Jalankan `pdm run python -m src.pipeline.ringkas_data` terlebih dahulu.")
        return
    df = pd.read_csv(path)
    total = df.drop(columns="Kelas").sum()
    rasio = total["Augmentasi"] / total["Train asli"]
    angka = lambda x: f"{int(x):,}".replace(",", ".")
    cols = st.columns(4)
    for col, label, nilai in zip(cols, ("Gambar awal", "Train asli", "Hasil augmentasi", "Train akhir"),
                                 ("Gambar awal", "Train asli", "Augmentasi", "Train akhir")):
        with col:
            stat(label, angka(total[nilai]))
    teks_rasio = f"{rasio:.2f}".replace(".", ",")
    st.write(f"Dari {angka(total['Gambar awal'])} gambar awal, setelah dibersihkan dan dibagi, "
             f"{angka(total['Train asli'])} gambar train diaugmentasi dengan tambahan {angka(total['Augmentasi'])} "
             f"gambar. Rasio asli : augmentasi = 1 : {teks_rasio} (batas modul 1 : 4). Val dan test tidak diaugmentasi.")
    if (df["Augmentasi"] > 4 * df["Train asli"]).any():
        st.warning("Ada kelas yang melebihi batas augmentasi 1 : 4.")
    st.caption("Teknik: flip, rotasi, crop-zoom, perubahan kecerahan/kontras/warna, dan blur ringan.")
    st.dataframe(df, hide_index=True, width="stretch")
