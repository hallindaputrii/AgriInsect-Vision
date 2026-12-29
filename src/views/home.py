"""Halaman beranda: gambaran proyek dan angka utama."""
import base64
import io
import random

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src.utils import config as C
from src.utils.ui import ROLE_CLASS, card, chip, pct, stat


def _angka():
    comp = C.REPORT_DIR / "model_comparison.csv"
    summ = C.REPORT_DIR / "dataset_summary.csv"
    acc = {}
    if comp.exists():
        t = pd.read_csv(comp).set_index("model")["test_accuracy"]
        acc = {"cnn": t.get("CNN Baseline"), "resnet50": t.get("ResNet50")}
    total = int(pd.read_csv(summ)["total"].sum()) if summ.exists() else None
    return acc, total


def _galeri():
    """Satu foto contoh dari data test untuk tiap kelas. Tombol mengacak ulang."""
    test_dir = C.SPLIT_DIR / "test"
    st.markdown("## Galeri spesimen")
    if not test_dir.is_dir():
        st.caption("Galeri muncul setelah folder data/split tersedia (jalankan prepare_data).")
        return
    if "galeri_seed" not in st.session_state:
        st.session_state["galeri_seed"] = 0
    if st.button("Acak foto"):
        st.session_state["galeri_seed"] += 1
    rng = random.Random(st.session_state["galeri_seed"])
    for baris in (C.CLASSES[:3], C.CLASSES[3:6], C.CLASSES[6:9], C.CLASSES[9:]):
        cols = st.columns(3, gap="medium")
        for col, cls in zip(cols, baris):
            files = sorted((test_dir / cls).glob("*.jpg"))
            with col:
                if files:
                    st.image(str(rng.choice(files)), width="stretch")
                st.markdown(
                    f'<div class="plate-name">{C.ID_NAMES[cls]}</div>'
                    f'{chip(C.ROLES[cls], ROLE_CLASS[C.ROLES[cls]])}'
                    f'<div class="plate">No. {C.CLASSES.index(cls) + 1:02d} · {cls}</div>',
                    unsafe_allow_html=True)
        st.markdown('<div style="height:1.1rem"></div>', unsafe_allow_html=True)


def _foto(cls):
    """Foto contoh dari data test sebagai data URI persegi panjang tegak (None bila tidak ada)."""
    files = sorted((C.SPLIT_DIR / "test" / cls).glob("*.jpg"))
    if not files:
        return None
    buf = io.BytesIO()
    with Image.open(files[0]) as im:
        ImageOps.fit(im.convert("RGB"), (300, 390)).save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _hero():
    """Pembuka bergaya papan spesimen."""
    kartu = ""
    for cls, ordo in (("butterfly", "Lepidoptera"), ("mantis", "Mantodea"), ("bee", "Hymenoptera")):
        if u := _foto(cls):
            kartu += (f'<figure><img src="{u}" alt="{C.ID_NAMES[cls]}">'
                      f'<figcaption><b>{C.ID_NAMES[cls]}</b><i>{ordo}</i></figcaption></figure>')
    st.markdown(f"""<style>
.papan{{border-top:3px double var(--rule);border-bottom:3px double var(--rule);padding:2rem 0 2.2rem;margin-bottom:2rem;
 display:flex;flex-wrap:wrap;gap:2.5rem;align-items:center}}
.papan-teks{{flex:1 1 22rem}}
.papan-judul{{font-family:var(--serif);font-size:clamp(1.9rem,3.2vw,2.9rem);line-height:1.14;font-weight:500;letter-spacing:-.02em}}
.papan p{{color:var(--muted);font-family:var(--serif);font-style:italic;font-size:1.08rem;line-height:1.65;margin-top:1.1rem}}
.spesimen{{flex:1 1 20rem;display:flex;justify-content:center;padding:1rem 0}}
.spesimen figure{{position:relative;width:34%;margin:0 -.5rem;padding:.55rem .55rem .7rem;background:#FBF7EA;color:#26241F;
 box-shadow:0 10px 24px rgba(0,0,0,.28);transform:rotate(-5deg);transition:transform .35s}}
.spesimen figure:nth-child(2){{transform:rotate(2deg) translateY(-1rem);z-index:1}}
.spesimen figure:nth-child(3){{transform:rotate(6deg)}}
.spesimen figure:hover{{transform:rotate(0) translateY(-1.2rem) scale(1.07);z-index:2}}
.spesimen figure::before{{content:"";position:absolute;top:-.45rem;left:calc(50% - .45rem);width:.9rem;height:.9rem;
 border-radius:50%;background:#A94B2C;box-shadow:0 3px 4px rgba(0,0,0,.35)}}
.spesimen img{{width:100%;display:block}}
.spesimen figcaption{{text-align:center;font-family:var(--serif);line-height:1.3;padding-top:.45rem;font-size:.9rem}}
.spesimen figcaption i{{display:block;font-size:.78rem;opacity:.7}}
.daftar{{display:grid;grid-template-columns:repeat(auto-fit,minmax(20rem,1fr));column-gap:3rem}}
.daftar div{{padding:.9rem 0 .9rem 1rem;border-bottom:1px solid var(--rule);border-left:4px solid var(--accent);margin-bottom:.6rem}}
.daftar b{{font-family:var(--serif);font-size:1.15rem}}
</style>
<div class="papan"><div class="papan-teks">
<div class="papan-judul">Klasifikasi Citra Serangga di Lahan Pertanian Menggunakan CNN Baseline dan ResNet50 dengan Interpretasi Grad-CAM</div>
<p>Tidak semua serangga di sawah dan kebun adalah musuh. Sebagian membantu bunga menjadi buah, sebagian lagi memangsa hama.</p>
</div><div class="spesimen">{kartu}</div></div>""", unsafe_allow_html=True)


def render():
    _hero()

    acc, total = _angka()
    angka = (("Gambar dipakai", f"{total:,}".replace(",", ".") if total else "-", "setelah dibersihkan"),
             ("Jenis serangga", str(C.NUM_CLASSES), "penyerbuk, predator, hama"),
             ("CNN Baseline", pct(acc["cnn"]) if acc.get("cnn") is not None else "-", "akurasi data test"),
             ("ResNet50", pct(acc["resnet50"]) if acc.get("resnet50") is not None else "-", "akurasi data test"))
    for col, (nama, nilai, ket) in zip(st.columns(4, gap="medium"), angka):
        with col:
            stat(nama, nilai, ket)

    _galeri()

    st.markdown("## Peran serangga di lahan")
    cols = st.columns(3)
    grup = [
        ("Penyerbuk", "pol", "Membantu bunga menjadi buah."),
        ("Predator hama", "pred", "Memangsa serangga perusak, jadi petani bisa mengurangi pestisida."),
        ("Hama", "pest", "Memakan daun, batang, atau buah dan menurunkan hasil panen."),
    ]
    for col, (peran, kind, ket) in zip(cols, grup):
        anggota = ", ".join(C.ID_NAMES[c] for c in C.CLASSES if C.ROLES[c] == peran)
        with col:
            card(peran, f"{ket}<br><br><b>{anggota}</b>", kind)

    st.markdown("## Isi aplikasi")
    menu = (("Klasifikasi", "unggah foto, lihat prediksi dan Grad-CAM"),
            ("Performa model", "akurasi dan metrik kedua model"),
            ("Analisis kesalahan", "kelas yang sering tertukar"),
            ("Ensiklopedia", "ciri dan peran tiap serangga"),
            ("Dataset", "jumlah gambar dan sumber data"))
    baris = "".join(f"<div><span><b>{j}</b><br>{k}</span></div>" for j, k in menu)
    st.markdown(f'<div class="daftar">{baris}</div>', unsafe_allow_html=True)
