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
        st.Page(home.render, title="Beranda", url_path="beranda", default=True),
        st.Page(classify.render, title="Klasifikasi", url_path="klasifikasi"),
        st.Page(performance.render, title="Performa model", url_path="performa"),
        st.Page(errors.render, title="Analisis kesalahan", url_path="kesalahan"),
        st.Page(encyclopedia.render, title="Ensiklopedia", url_path="ensiklopedia"),
        st.Page(dataset.render, title="Dataset", url_path="dataset"),
    ],
    position="sidebar",
)
halaman.run()
