"""Fungsi bantu untuk aplikasi Streamlit: memuat model, prediksi, dan komponen tampilan."""
import base64
import hashlib
import io
import threading

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.utils import config as C

MODEL_KEYS = {"CNN Baseline": ["cnn"], "ResNet50": ["resnet50"], "Bandingkan keduanya": ["cnn", "resnet50"]}
ROLE_CLASS = {"Penyerbuk": "pol", "Predator hama": "pred", "Hama": "pest"}


# ---------------------------------------------------------------- model
# ---------------------------------------------------------------- model
_MODELS = {}
_LOCK = threading.Lock()


def load_model(kind):
    """
    Memuat model hanya ketika diperlukan.
    Model yang sudah dimuat disimpan selama aplikasi berjalan.
    """
    if kind in _MODELS:
        return _MODELS[kind]

    with _LOCK:
        if kind in _MODELS:
            return _MODELS[kind]

        path = C.model_path(kind)

        if not path.exists():
            return None

        import tensorflow as tf
        from src.utils import model_utils  # registrasi custom layer

        model = tf.keras.models.load_model(path)
        _MODELS[kind] = model

        return model


# ---------------------------------------------------------------- preprocessing
def to_array(img):
    """
    Mengubah gambar menjadi RGB dengan ukuran input model.
    """
    return np.asarray(
        img.convert("RGB").resize(C.IMG_SIZE),
        dtype=np.float32
    )


# ---------------------------------------------------------------- prediction cache
@st.cache_data(show_spinner=False, max_entries=64)
def _prediksi(kind, digest, _arr):
    """
    Prediksi biasa tanpa Grad-CAM.
    Hanya menjalankan forward pass.
    """
    model = load_model(kind)

    if model is None:
        return None

    batch = np.expand_dims(_arr, axis=0)

    probs = model(batch, training=False).numpy()[0]
    idx = int(np.argmax(probs))

    return probs, idx


# ---------------------------------------------------------------- Grad-CAM cache
@st.cache_data(show_spinner=False, max_entries=32)
def _hitung_gradcam(kind, digest, _arr):
    """
    Prediksi sekaligus perhitungan Grad-CAM.
    """
    from src.utils.gradcam import make_gradcam

    model = load_model(kind)

    if model is None:
        return None

    batch = np.expand_dims(_arr, axis=0)

    cam, probs, idx = make_gradcam(model, batch)

    return cam, probs, idx


def analisis(kind, arr):
    """
    Menghasilkan Grad-CAM, probabilitas, dan indeks kelas.
    """
    if load_model(kind) is None:
        return None

    digest = hashlib.md5(arr.tobytes()).hexdigest()

    return _hitung_gradcam(kind, digest, arr)


# ---------------------------------------------------------------- prediction and explanation
def predict_and_explain(
    kind,
    arr,
    with_cam,
    class_index=None,
    alpha=0.45
):
    """
    Jika with_cam=False:
        Prediksi biasa.

    Jika with_cam=True:
        Prediksi dan Grad-CAM.
    """
    if load_model(kind) is None:
        return None

    digest = hashlib.md5(arr.tobytes()).hexdigest()

    if with_cam:
        from src.utils.gradcam import overlay_heatmap
        out = _hitung_gradcam(kind, digest, arr)

        if out is None:
            return None

        cam, probs, idx = out

        overlay = overlay_heatmap(
            arr.astype("uint8"),
            cam,
            alpha
        )

        return probs, idx, overlay

    # Tidak menjalankan Grad-CAM ketika toggle dimatikan.
    out = _prediksi(kind, digest, arr)

    if out is None:
        return None

    probs, idx = out

    return probs, idx, None
# ---------------------------------------------------------------- teks dan komponen
def pct(x, digits=1):
    """0.9113 -> '91,1%' (format Indonesia)."""
    return f"{x * 100:.{digits}f}".replace(".", ",") + "%"


def label_text(cls):
    return f"{C.ID_NAMES[cls]} ({cls})"


def tema_sekarang():
    jenis = getattr(getattr(st, "context", None), "theme", None)
    return getattr(jenis, "type", None) or "light"


def header(kicker, title, lead=None):
    """Header halaman yang ringkas; pengaturan tema memakai menu bawaan Streamlit."""
    st.markdown(f'<div class="kicker">{kicker}</div>', unsafe_allow_html=True)
    html = f'<div class="page-title">{title}</div>'
    if lead:
        html += f'<p class="lead">{lead}</p>'
    st.markdown(html, unsafe_allow_html=True)


def chip(text, kind):
    return f'<span class="chip {kind}">{text}</span>'


def role_chip(cls):
    role = C.ROLES[cls]
    return chip(role, ROLE_CLASS[role])


def stat(label, value, note=""):
    note_html = f'<div class="stat-note">{note}</div>' if note else ""
    st.markdown(
        f'<div class="stat"><div class="stat-num">{value}</div>'
        f'<div class="stat-label">{label}</div>{note_html}</div>', unsafe_allow_html=True)


def card(title, text, kind=""):
    st.markdown(f'<div class="card {kind}"><h4>{title}</h4><p>{text}</p></div>', unsafe_allow_html=True)


def model_scores(kind):
    """Akurasi test dan macro F1 model dari reports/model_comparison.csv (None kalau belum ada)."""
    path = C.REPORT_DIR / "model_comparison.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path).set_index("model")
    nama = C.MODEL_LABELS[kind]
    if nama not in df.index:
        return None
    return float(df.loc[nama, "test_accuracy"]), float(df.loc[nama, "macro_f1"])


def prob_list(probs, idx):
    """Daftar peluang untuk semua kelas, dari yang tertinggi, lengkap dengan persen."""
    rows = []
    for rank, i in enumerate(np.argsort(probs)[::-1]):
        cls = C.CLASSES[i]
        cls_top = " top" if rank == 0 else ""
        rows.append(
            f'<div class="prow{cls_top}"><span class="pname">{C.ID_NAMES[cls]}</span>'
            f'<span class="pbar"><i style="width:{max(probs[i] * 100, 0.6):.1f}%"></i></span>'
            f'<span class="pval">{pct(probs[i])}</span></div>')
    return '<div class="plist-title">Peluang tiap kelas</div>' + "".join(rows)


def game_tunggu(nama_model, arr):
    """Foto yang dianalisis diamati dengan lup; ada serangga kecil untuk ditangkap."""
    buf = io.BytesIO()
    Image.fromarray(arr.astype("uint8")).resize((320, 320)).save(buf, "JPEG", quality=85)
    foto = base64.b64encode(buf.getvalue()).decode()
    html = """
<style>
body{margin:0;font-family:Georgia,serif;user-select:none}
.k{background:#17301F;color:#EFE8D4;border-radius:14px;padding:12px;text-align:center}
#a{position:relative;width:100%;max-width:250px;aspect-ratio:1;margin:8px auto;box-sizing:border-box;overflow:hidden;border:5px solid #FBF5E4;cursor:crosshair;touch-action:none}
#a img{position:absolute;inset:0;width:100%;height:100%;filter:brightness(.3) sepia(.5)}
#a #t{filter:none;clip-path:circle(21% at var(--x,50%) var(--y,50%))}
#r{position:absolute;width:42%;height:42%;box-sizing:border-box;border:4px solid #D9A66A;border-radius:50%;transform:translate(-50%,-50%);pointer-events:none}
#b{position:absolute;width:38px;height:38px;padding:4px;transition:left .7s,top .7s;cursor:pointer}
</style>
<div class="k"><i>NAMA sedang mengamati...</i>
<div id="a"><img src="data:image/jpeg;base64,FOTO"><img id="t" src="data:image/jpeg;base64,FOTO"><div id="r"></div>
<svg id="b" viewBox="0 0 24 24" stroke="#FBF5E4" stroke-width="1.6" fill="#A94B2C"><path d="M7 9 2 6M7 13H1M8 17l-5 4M17 9l5-3M17 13h6M16 17l5 4M10 6 7 2M14 6l3-4"/><ellipse cx="12" cy="13" rx="6" ry="8"/><path d="M12 6v15"/></svg></div>
<div id="s" style="font-size:14px">Geser lup, ketuk serangganya. Skor: 0</div></div>
<script>
const a=document.getElementById("a"),t=document.getElementById("t"),r=document.getElementById("r"),b=document.getElementById("b");
let n=0,diam=0,w=0;
function lup(x,y){t.style.setProperty("--x",x+"px");t.style.setProperty("--y",y+"px");r.style.left=x+"px";r.style.top=y+"px";}
a.onpointerdown=a.onpointermove=e=>{const k=a.getBoundingClientRect();diam=Date.now()+1500;lup(e.clientX-k.left-5,e.clientY-k.top-5);};
setInterval(()=>{w+=.04;if(Date.now()>diam){const m=a.clientWidth/2;lup(m+m*.6*Math.sin(w),m+m*.55*Math.sin(w*1.7));}},30);
function pindah(){const m=Math.max(0,a.clientWidth-50);b.style.left=Math.random()*m+"px";b.style.top=Math.random()*m+"px";b.style.transform="rotate("+Math.random()*360+"deg)";}
b.onpointerdown=()=>{document.getElementById("s").textContent="Skor: "+(++n);pindah();};
pindah();setInterval(pindah,1200);
</script>""".replace("NAMA", nama_model).replace("FOTO", foto)
    if hasattr(st, "iframe"):
        st.iframe(html, height=370)
    else:  # Streamlit lama
        st.components.v1.html(html, height=370)


def show_result(kind, arr, with_cam, true_cls=None, threshold=0.0, alpha=0.45):
    """Tampilkan hasil dan kembalikan data terstruktur untuk history."""
    import time

    started = time.perf_counter()
    tunggu = st.empty()
    with tunggu.container():
        game_tunggu(C.MODEL_LABELS[kind], arr)
    try:
        out = predict_and_explain(kind, arr, with_cam, alpha=alpha)
    finally:
        tunggu.empty()
    elapsed = time.perf_counter() - started

    if out is None:
        st.info(f"Model {C.MODEL_LABELS[kind]} belum tersedia. Taruh file model di {C.model_path(kind).parent}.")
        return None

    probs, idx, overlay = out
    pred = C.CLASSES[idx]
    confidence = float(probs[idx])
    skor = model_scores(kind)
    skor_html = f" · akurasi test {pct(skor[0])}" if skor else ""
    ordo = {"bee": "Hymenoptera", "butterfly": "Lepidoptera", "moth": "Lepidoptera", "caterpillar": "Lepidoptera",
            "ladybugs": "Coleoptera", "beetle": "Coleoptera", "dragonfly": "Odonata", "mantis": "Mantodea",
            "grasshopper": "Orthoptera", "fly": "Diptera"}[pred]
    st.markdown(
        f'<div class="label-spes"><div><div class="latin">Hasil identifikasi {C.MODEL_LABELS[kind]}{skor_html}</div>'
        f'<div class="nama">{C.ID_NAMES[pred]}</div><div class="latin">Ordo {ordo} · label {pred}</div>'
        f'<div class="cap">{C.ROLES[pred]}</div></div>'
        f'<div class="dial" style="--p:{confidence * 100:.1f}"><div>{pct(confidence)}<small>keyakinan</small></div></div></div>',
        unsafe_allow_html=True)
    if confidence < threshold:
        st.markdown(
            f'<div class="note"><b>Model kurang yakin</b> (di bawah batas {pct(threshold, 0)}). '
            'Bisa jadi fotonya buram, serangganya terlalu kecil, atau bukan salah satu dari 10 kelas yang dikenal.</div>',
            unsafe_allow_html=True)
    if true_cls is not None:
        if pred == true_cls:
            st.markdown('<span class="verdict-ok">Prediksi benar</span>', unsafe_allow_html=True)
        else:
            st.markdown(
                f'<span class="verdict-bad">Prediksi salah, kelas asli: {label_text(true_cls)}</span>',
                unsafe_allow_html=True)
    st.caption(f"Waktu proses: {elapsed:.1f} detik".replace(".", ","))
    st.markdown(prob_list(probs, idx), unsafe_allow_html=True)
    if overlay is not None:
        st.image(overlay, caption=f"Grad-CAM untuk kelas {pred}", width="stretch")

    return {
        "kind": kind,
        "model": C.MODEL_LABELS[kind],
        "predicted_class": pred,
        "predicted_label": C.ID_NAMES[pred],
        "confidence": confidence,
        "elapsed_seconds": float(elapsed),
        "true_class": true_cls,
        "correct": (pred == true_cls) if true_cls is not None else None,
        "probabilities": [float(x) for x in probs],
    }


def show_report_image(name, caption_text=None):
    path = C.REPORT_DIR / name
    if path.exists():
        st.image(str(path), caption=caption_text, width="stretch")
    else:
        st.caption(f"Belum ada {name}. Jalankan `pdm run evaluate`.")
