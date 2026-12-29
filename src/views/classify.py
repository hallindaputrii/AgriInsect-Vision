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
    top = st.columns([4, 1], vertical_alignment="center")
    top[0].caption(f"{len(history)} riwayat terakhir · tersimpan selama sesi aplikasi")
    if top[1].button("Hapus semua", key="clear_class_history", width="stretch"):
        st.session_state[HISTORY_KEY] = []
        st.rerun()

    for start in range(0, len(history), 3):
        for col, item in zip(st.columns(3, gap="medium"), history[start:start + 3]):
            with col, st.container(border=True):
                st.image(item["image"], width="stretch")
                for result in item["results"]:
                    tanda = {True: " ✓", False: " ✗"}.get(result.get("correct"), "")
                    st.markdown(f"**{result['predicted_label']}** · {pct(result['confidence'])}{tanda}")
                    st.caption(f"{result['model']} · {result['elapsed_seconds']:.2f} detik")
                if item.get("true_class"):
                    st.caption(f"Label asli: {item['true_class']}")
                st.caption(item["created_at"])


def _kosong():
    st.markdown(
        '<div style="border:2px dashed var(--rule);border-radius:20px;padding:4rem 1.5rem;text-align:center">'
        '<div style="font:700 1.6rem var(--serif)">Hasil identifikasi muncul di sini</div>'
        '<div style="color:var(--muted);margin-top:.5rem">Pilih atau unggah foto serangga di sebelah kiri.</div></div>',
        unsafe_allow_html=True)


def _hasil(img, label, kinds, choice, with_cam, batas, alpha, true_cls=None):
    arr = to_array(img)
    signature = hashlib.sha256(
        arr.tobytes() + choice.encode() + str(with_cam).encode() + str(true_cls).encode()
    ).hexdigest()

    ringkasan = st.empty()
    results = []
    for col, kind in zip(st.columns(len(kinds), gap="medium"), kinds):
        with col:
            result = show_result(kind, arr, with_cam, true_cls, batas, alpha)
            if result:
                results.append(result)

    if len(results) == 2:
        a, b = results
        if a["predicted_class"] == b["predicted_class"]:
            ringkasan.success(f"Kedua model sepakat: **{a['predicted_label']}**")
        else:
            ringkasan.warning(f"Model berbeda pendapat: {a['model']} menebak **{a['predicted_label']}**, "
                              f"{b['model']} menebak **{b['predicted_label']}**")
    if results:
        _save_history(img, label, choice, results, signature, true_cls)


def _sumber(mode):
    """Widget sumber gambar. Mengembalikan (gambar, keterangan, kelas_asli) atau None."""
    if mode == "Unggah gambar":
        file = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png", "webp"], key="classification_upload")
        return (Image.open(file), file.name, None) if file else None
    if mode == "Ambil foto":
        st.caption("Untuk kamera belakang di HP, pakai Unggah gambar lalu pilih Kamera.")
        foto = st.camera_input("Ambil foto", key="classification_camera")
        return (Image.open(foto), "Foto kamera", None) if foto else None

    test_dir = C.SPLIT_DIR / "test"
    if not test_dir.is_dir():
        st.info("Folder data test belum ada. Jalankan `pdm run prepare`.")
        return None
    cls = st.selectbox("Kelas gambar", ["Semua kelas"] + C.CLASSES,
                       format_func=lambda x: x if x == "Semua kelas" else label_text(x), key="classification_test_class")
    if st.button("Ambil gambar acak", key="classification_random_test", width="stretch") or "demo_path" not in st.session_state:
        pool = C.CLASSES if cls == "Semua kelas" else [cls]
        files = [p for c in pool for p in (test_dir / c).glob("*.jpg")]
        if files:
            chosen = random.choice(files)
            st.session_state["demo_path"] = str(chosen)
            st.session_state["demo_cls"] = chosen.parent.name
    path = st.session_state.get("demo_path")
    if path and Path(path).exists():
        true_cls = st.session_state["demo_cls"]
        return Image.open(path), f"Data test · kelas asli: {true_cls}", true_cls
    return None


def render():
    header("Klasifikasi", "Klasifikasi Gambar Serangga",
           "Unggah foto, ambil foto, atau pilih gambar dari data test. Lihat prediksi, keyakinan model, dan Grad-CAM.")

    with st.container(border=True):
        a, b = st.columns([3, 2], vertical_alignment="center")
        choice = a.radio("Model yang digunakan", list(MODEL_KEYS), horizontal=True, key="classification_model_choice")
        with_cam = b.toggle("Tampilkan Grad-CAM (lebih lambat)", value=False, key="classification_gradcam")
        with st.expander("Pengaturan lanjutan"):
            c1, c2 = st.columns(2)
            batas = c1.slider("Batas keyakinan", 0, 90, 50, 5, format="%d%%") / 100
            alpha = c2.slider("Kekuatan warna Grad-CAM", 20, 80, 45, 5, format="%d%%") / 100

    left, right = st.columns([1.15, 1.85], gap="large")
    with left, st.container(key="foto"):
        st.markdown("### Foto serangga")
        mode = st.segmented_control("Sumber gambar", MODE, default=MODE[0], key="classification_source",
                                    label_visibility="collapsed") or MODE[0]
        data = _sumber(mode)
        if data:
            data = (data[0].convert("RGB"), data[1], data[2])
            st.session_state["foto_terakhir"] = data
        elif "foto_terakhir" in st.session_state:  # kembali dari halaman lain
            data = st.session_state["foto_terakhir"]
            if st.button("Hapus foto ini", key="hapus_foto", width="stretch"):
                del st.session_state["foto_terakhir"]
                st.rerun()
        if data:
            img = data[0]
            st.image(img, caption=data[1], width="stretch")
    with right, st.container(key="hasil"):
        st.markdown("### Hasil identifikasi")
        if data:
            _hasil(img, data[1], MODEL_KEYS[choice], choice, with_cam, batas, alpha, data[2])
        else:
            _kosong()

    st.divider()
    _render_history()
