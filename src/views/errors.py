"""Halaman analisis kesalahan klasifikasi di data test."""
import pandas as pd
import streamlit as st
from src.utils import config as C
from src.utils.ui import header, stat

def _show_image(filename, heading):
    st.markdown(f"**{heading}**")
    path = C.REPORT_DIR / filename
    if path.exists():
        st.image(str(path), width="stretch")
    else:
        st.caption(f"{filename} belum tersedia di folder reports.")

PERAN = {"Tertukar dalam peran yang sama": "Salah prediksi, kelompok peran sama",
         "Tertukar antar peran": "Salah prediksi, kelompok peran berbeda"}
KOLOM = {"true": "Label sebenarnya", "pred": "Hasil prediksi", "count": "Jumlah kesalahan",
         "confidence": "Keyakinan", "true_role": "Peran sebenarnya", "pred_role": "Peran hasil prediksi",
         "same_role": "Kelompok peran sama"}


def _total_test(kind):
    """Jumlah data test, dibaca dari baris 'accuracy' pada classification report."""
    p = C.REPORT_DIR / f"classification_report_{kind}.txt"
    if p.exists():
        for baris in p.read_text().splitlines():
            b = baris.split()
            if b and b[0] == "accuracy":
                return int(b[-1])
    return None


def render():
    header(
        "Evaluasi kesalahan", "Analisis Kesalahan",
        "Tinjau pola kesalahan klasifikasi dan interpretasi Grad-CAM dari laporan evaluasi yang tersimpan."
    )
    kind = st.radio("Pilih model", ["cnn", "resnet50"], format_func=C.MODEL_LABELS.get, horizontal=True)
    err_path = C.REPORT_DIR / f"errors_{kind}.csv"
    if not err_path.exists():
        st.warning("Laporan kesalahan untuk model ini belum tersedia. Halaman ini tidak menjalankan evaluasi otomatis.")
        return
    err = pd.read_csv(err_path)
    c1, c2, c3 = st.columns(3)
    with c1:
        total = _total_test(kind)
        stat("Prediksi tidak tepat", str(len(err)), f"dari {total} gambar test" if total else "pada data test")
    role_path = C.REPORT_DIR / f"role_errors_{kind}.csv"
    if role_path.exists():
        role = pd.read_csv(role_path)
        for col, (_, row) in zip((c2, c3), role.iterrows()):
            with col:
                stat(PERAN.get(row.iloc[0], row.iloc[0]), str(row.iloc[1]))

    if total:
        rate = len(err) / total * 100
        persen = lambda x: f"{x:.2f}".replace(".", ",") + "%"
        st.info(f"Error rate = {len(err)} / {total} = {persen(rate)}, sehingga akurasi = {persen(100 - rate)}.")

    st.markdown("### Pasangan kelas dengan kesalahan terbanyak")
    confusion_path = C.REPORT_DIR / f"top_confusions_{kind}.csv"
    if confusion_path.exists():
        top = pd.read_csv(confusion_path).head(10)
        top["true"], top["pred"] = top["true"].str.capitalize(), top["pred"].str.capitalize()
        st.dataframe(top.rename(columns={"true": "Label sebenarnya", "pred": "Diprediksi sebagai", "count": "Jumlah"}),
                     hide_index=True, width="stretch")
    else:
        st.caption("Ringkasan pasangan kelas tertukar belum tersedia.")

    st.markdown("### Contoh kesalahan prediksi")
    _show_image(f"misclassified_{kind}.png", "Contoh gambar yang salah diklasifikasikan")

    st.markdown("### Interpretasi Grad-CAM")
    st.caption("Pilih tab untuk melihat tiap kelompok dengan ukuran penuh.")
    salah, benar = st.tabs(["Prediksi salah", "Prediksi benar"])
    with salah:
        _show_image(f"gradcam_errors_{kind}.png", "Contoh prediksi yang salah")
    with benar:
        _show_image(f"gradcam_per_class_{kind}.png", "Contoh prediksi benar per kelas")

    with st.expander("Lihat daftar kesalahan lengkap"):
        st.dataframe(err.drop(columns=["file"], errors="ignore").rename(columns=KOLOM), hide_index=True, width="stretch")
