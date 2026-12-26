"""Halaman adu tebak: pengguna menebak jenis serangga, lalu dibandingkan dengan kedua model."""
import random

import streamlit as st
from PIL import Image, ImageEnhance, ImageFilter

from src.utils import config as C
from src.utils.ui import analisis, header, label_text, pct, stat, to_array

KINDS = ("cnn", "resnet50")
LEVEL = ["Foto asli", "Potongan acak", "Buram dan gelap"]
KET = {
    "Foto asli": "Gambar apa adanya dari data test.",
    "Potongan acak": "Hanya separuh gambar yang terlihat, dipotong di tempat acak lalu diperbesar.",
    "Buram dan gelap": "Gambar diburamkan dan digelapkan, seperti foto yang diambil dengan buruk.",
}


def _ubah(img, level, seed):
    rng = random.Random(seed)
    if level == "Potongan acak":
        w, h = img.size
        cw, ch = int(w * 0.5), int(h * 0.5)
        x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
        return img.crop((x, y, x + cw, y + ch)).resize((w, h))
    if level == "Buram dan gelap":
        return ImageEnhance.Brightness(img.filter(ImageFilter.GaussianBlur(5))).enhance(0.55)
    return img


def _baru():
    files = [p for c in C.CLASSES for p in (C.SPLIT_DIR / "test" / c).glob("*.jpg")]
    chosen = random.choice(files)
    st.session_state.update(g_path=str(chosen), g_kelas=chosen.parent.name, g_seed=random.random(),
                            g_jawab=None, g_hasil=None)


def _ulang():
    st.session_state.update(g_skor={"kamu": 0, "cnn": 0, "resnet50": 0}, g_ronde=0)
    _baru()


def _kunci(tebakan, img):
    arr = to_array(img)
    benar = st.session_state["g_kelas"]
    hasil = {}
    for kind in KINDS:
        out = analisis(kind, arr)
        if out is not None:
            _, probs, idx = out
            hasil[kind] = (C.CLASSES[idx], float(probs[idx]))
    skor = st.session_state["g_skor"]
    skor["kamu"] += int(tebakan == benar)
    for kind, (pred, _) in hasil.items():
        skor[kind] += int(pred == benar)
    st.session_state["g_ronde"] += 1
    st.session_state["g_jawab"] = tebakan
    st.session_state["g_hasil"] = hasil


def _skor(label, benar, ronde):
    persen = pct(benar / ronde, 0) if ronde else "-"
    stat(label, f"{benar}", f"benar, {persen}")


def render():
    header("Adu tebak", "Adu Tebak: Kamu atau Model",
           "Tebak jenis serangga dari foto data test, lalu bandingkan dengan jawaban CNN Baseline dan ResNet50. "
           "Naikkan tingkat kesulitan supaya adil: foto asli mudah dikenali manusia karena sudah sering dilihat.")
    if not (C.SPLIT_DIR / "test").is_dir():
        st.info("Folder data test belum ada. Jalankan `pdm run prepare` dulu.")
        return
    if "g_skor" not in st.session_state:
        _ulang()

    level = st.segmented_control("Tingkat kesulitan", LEVEL, default=LEVEL[0]) or LEVEL[0]
    st.caption(KET[level])
    skor, ronde = st.session_state["g_skor"], st.session_state["g_ronde"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        stat("Ronde", str(ronde))
    with c2:
        _skor("Kamu", skor["kamu"], ronde)
    with c3:
        _skor("CNN Baseline", skor["cnn"], ronde)
    with c4:
        _skor("ResNet50", skor["resnet50"], ronde)
    st.write("")

    img = _ubah(Image.open(st.session_state["g_path"]).convert("RGB"), level, st.session_state["g_seed"])
    kiri, kanan = st.columns([1, 1.4], gap="large")
    with kiri:
        st.image(img, caption=f"Ronde {ronde + (0 if st.session_state['g_jawab'] is not None else 1)} · {level}", width="stretch")
    with kanan:
        if st.session_state["g_jawab"] is None:
            tebakan = st.selectbox("Menurutmu ini apa?", C.CLASSES, index=None,
                                   placeholder="Pilih jenis serangga", format_func=label_text)
            if st.button("Kunci jawaban", disabled=tebakan is None):
                with st.spinner("Model sedang menebak..."):
                    _kunci(tebakan, img)
                st.rerun()
        else:
            benar, tebakan = st.session_state["g_kelas"], st.session_state["g_jawab"]
            ok = tebakan == benar
            st.markdown(f'<div class="kicker">Jawaban yang benar</div>'
                        f'<div class="result-name">{C.ID_NAMES[benar]}</div>'
                        f'<div class="spec">kelas: {benar}</div>', unsafe_allow_html=True)
            st.markdown(
                f'<p class="{"verdict-ok" if ok else "verdict-bad"}" style="margin-top:.8rem">'
                f'Tebakanmu: {C.ID_NAMES[tebakan]}, {"benar" if ok else "salah"}</p>', unsafe_allow_html=True)
            for kind, (pred, conf) in (st.session_state["g_hasil"] or {}).items():
                betul = pred == benar
                st.markdown(
                    f'<div class="result {"pred" if betul else "pest"}" style="padding:.7rem 1rem">'
                    f'<div class="kicker" style="margin-bottom:.2rem">{C.MODEL_LABELS[kind]}</div>'
                    f'<b style="font-size:1.2rem">{C.ID_NAMES[pred]}</b> · keyakinan {pct(conf)} · '
                    f'<span class="{"verdict-ok" if betul else "verdict-bad"}">{"benar" if betul else "salah"}</span></div>',
                    unsafe_allow_html=True)
            if st.button("Ronde berikutnya"):
                _baru()
                st.rerun()
    st.write("")
    if st.button("Mulai ulang skor"):
        _ulang()
        st.rerun()
