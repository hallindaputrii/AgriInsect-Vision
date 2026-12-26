"""Halaman klasifikasi dengan riwayat prediksi per sesi."""
import hashlib
import io
import random
from datetime import datetime
from pathlib import Path

import streamlit as st
from PIL import Image

from src.utils import config as C
from src.utils.ui import MODEL_KEYS, header, label_text, show_result, to_array, pct

MODE = ["Unggah gambar", "Ambil foto", "Data test"]
HISTORY_KEY = "classification_history"
MAX_HISTORY = 30


def _image_bytes(img):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=82)
    return buf.getvalue()


def _save_history(img, label, choice, results, signature, true_cls=None):
    if not results:
        return
    history = st.session_state.setdefault(HISTORY_KEY, [])
    if history and history[0].get("signature") == signature:
        return
    entry = {
        "id": signature,
        "signature": signature,
        "created_at": datetime.now().strftime("%d %b %Y, %H:%M:%S"),
        "image": _image_bytes(img),
        "source": label,
        "selection": choice,
        "true_class": true_cls,
        "results": results,
    }
    history.insert(0, entry)
    del history[MAX_HISTORY:]


def _render_history():
    st.markdown("## Riwayat prediksi")
    history = st.session_state.get(HISTORY_KEY, [])
    if not history:
        st.caption("Belum ada riwayat. Lakukan klasifikasi untuk menyimpan hasil pertama.")
        return
    top = st.columns([4, 1])
    top[0].caption(f"{len(history)} riwayat terakhir · tersimpan selama sesi aplikasi")
    if top[1].button("Hapus semua", key="clear_class_history", use_container_width=True):
        st.session_state[HISTORY_KEY] = []
        st.rerun()

    for number, item in enumerate(history):
        with st.container(border=True):
            left, right = st.columns([1, 4], gap="medium")
            with left:
                st.image(item["image"], use_container_width=True)
            with right:
                st.markdown(f"**{item['created_at']}** · {item['source']}")
                st.caption(f"Mode model: {item['selection']}")
                cols = st.columns(max(1, len(item['results'])))
                for col, result in zip(cols, item["results"]):
                    with col:
                        st.markdown(f"**{result['model']}**")
                        st.markdown(f"{result['predicted_label']} · **{pct(result['confidence'])}**")
                        st.caption(f"Waktu: {result['elapsed_seconds']:.2f} detik")
                        if result.get("correct") is True:
                            st.success("Sesuai label asli")
                        elif result.get("correct") is False:
                            st.warning(f"Label asli: {result['true_class']}")
                if len(item["results"]) == 2:
                    best = max(item["results"], key=lambda x: x["confidence"])
                    st.caption(f"Perbandingan: CNN dan ResNet50 · confidence tertinggi pada {best['model']} ({pct(best['confidence'])}).")


def _tampilkan(img, label, kinds, choice, with_cam, batas, alpha, true_cls=None):
    img = img.convert("RGB")
    arr = to_array(img)
    signature = hashlib.sha256(
        arr.tobytes() + choice.encode() + str(with_cam).encode() + str(true_cls).encode()
    ).hexdigest()

    left, right = st.columns([1, 2.2], gap="large")
    with left:
        st.image(img, caption=label, use_container_width=True)
        st.caption("Gambar masukan")
    results = []
    with right:
        st.markdown("### Hasil dan performa prediksi")
        cols = st.columns(len(kinds), gap="medium")
        for col, kind in zip(cols, kinds):
            with col:
                result = show_result(kind, arr, with_cam, true_cls, batas, alpha)
                if result:
                    results.append(result)

    if results:
        _save_history(img, label, choice, results, signature, true_cls)


def render():
    header("Klasifikasi", "Klasifikasi Gambar Serangga",
           "Unggah foto, ambil foto, atau pilih gambar dari data test. Lihat prediksi, confidence, dan interpretasi Grad-CAM.")

    choice = st.radio("Model yang digunakan", list(MODEL_KEYS), horizontal=True, key="classification_model_choice")
    c1, c2, c3 = st.columns([2, 2, 1], vertical_alignment="center")
    batas = c1.slider("Batas keyakinan", 0, 90, 50, 5, format="%d%%") / 100
    alpha = c2.slider("Kekuatan warna Grad-CAM", 20, 80, 45, 5, format="%d%%") / 100
    with_cam = c3.toggle("Tampilkan Grad-CAM (lebih lambat)", value=False, key="classification_gradcam")
    kinds = MODEL_KEYS[choice]
    mode = st.segmented_control("Sumber gambar", MODE, default=MODE[0], key="classification_source") or MODE[0]

    if mode == "Unggah gambar":
        file = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png", "webp"], key="classification_upload")
        if file:
            _tampilkan(Image.open(file), file.name, kinds, choice, with_cam, batas, alpha)

    elif mode == "Ambil foto":
        st.caption("Arahkan kamera ke serangga dan usahakan objek terlihat jelas.")
        foto = st.camera_input("Ambil foto", key="classification_camera")
        if foto:
            _tampilkan(Image.open(foto), "Foto kamera", kinds, choice, with_cam, batas, alpha)

    else:
        test_dir = C.SPLIT_DIR / "test"
        if not test_dir.is_dir():
            st.info("Folder data test belum ada. Jalankan `pdm run prepare`.")
            _render_history()
            return
        cls = st.selectbox("Kelas gambar", ["Semua kelas"] + C.CLASSES,
                           format_func=lambda x: x if x == "Semua kelas" else label_text(x), key="classification_test_class")
        if st.button("Ambil gambar acak", key="classification_random_test") or "demo_path" not in st.session_state:
            pool = C.CLASSES if cls == "Semua kelas" else [cls]
            files = [p for c in pool for p in (test_dir / c).glob("*.jpg")]
            if files:
                chosen = random.choice(files)
                st.session_state["demo_path"] = str(chosen)
                st.session_state["demo_cls"] = chosen.parent.name
        path = st.session_state.get("demo_path")
        if path and Path(path).exists():
            true_cls = st.session_state["demo_cls"]
            _tampilkan(Image.open(path), f"Data test · kelas asli: {true_cls}", kinds, choice, with_cam, batas, alpha, true_cls)

    st.divider()
    _render_history()
