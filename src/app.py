"""Aplikasi Streamlit - klasifikasi serangga terkait ekosistem pertanian.

Jalankan:  pdm run app   (streamlit run streamlit_app.py)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # supaya "from src..." bisa dibaca saat dijalankan lewat streamlit

import streamlit as st

from src.views import classify, dataset, encyclopedia, errors, home, performance

st.set_page_config(page_title="Serangga di Lahan Pertanian", layout="wide", initial_sidebar_state="expanded")

# Tema terang/gelap ditangani Streamlit (config.toml); CSS hanya perlu dimuat sekali per run.
css = (ROOT / "assets" / "styles.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

halaman = st.navigation(
    [
        st.Page(home.render, title="Beranda", icon=":material/home:", url_path="beranda", default=True),
        st.Page(classify.render, title="Klasifikasi", icon=":material/photo_camera:", url_path="klasifikasi"),
        st.Page(performance.render, title="Performa model", icon=":material/monitoring:", url_path="performa"),
        st.Page(errors.render, title="Analisis kesalahan", icon=":material/search:", url_path="kesalahan"),
        st.Page(encyclopedia.render, title="Ensiklopedia", icon=":material/menu_book:", url_path="ensiklopedia"),
        st.Page(dataset.render, title="Dataset", icon=":material/photo_library:", url_path="dataset"),
    ],
    position="sidebar",
)
# pilihan di halaman Klasifikasi tetap diingat saat berpindah halaman
for kunci in ("classification_model_choice", "classification_gradcam", "classification_source"):
    if kunci in st.session_state:
        st.session_state[kunci] = st.session_state[kunci]

halaman.run()
