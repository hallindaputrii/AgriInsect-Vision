"""Titik masuk aplikasi (nama file ini dikenali Streamlit Community Cloud).

Isi aplikasinya ada di src/app.py. Jalankan:  streamlit run streamlit_app.py
"""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "src" / "app.py"), run_name="__main__")
