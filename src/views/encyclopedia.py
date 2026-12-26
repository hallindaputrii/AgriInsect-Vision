"""Halaman ensiklopedia edukasi untuk 10 kelas serangga pada dataset UAP."""
import streamlit as st

from src.utils import config as C
from src.utils.ui import ROLE_CLASS, chip, header, label_text

# Materi bersifat pengenalan umum. Peran pada proyek mengikuti pengelompokan dataset,
# bukan klaim bahwa seluruh spesies dalam kelompok tersebut selalu berperan sama.
INFO = {
    "bee": {
        "scientific": "Kelompok lebah (superfamili Apoidea)",
        "feature": "Tubuh umumnya berbulu dan memiliki struktur yang membantu membawa serbuk sari.",
        "role": "Membantu penyerbukan ketika mengunjungi bunga untuk memperoleh nektar atau serbuk sari.",
        "use": "Penyerbukan oleh lebah dapat mendukung pembentukan buah dan biji pada berbagai tanaman budidaya.",
        "fact": "Tidak semua lebah hidup berkoloni besar; banyak spesies lebah hidup soliter.",
    },
    "butterfly": {
        "scientific": "Ordo Lepidoptera (kupu-kupu)",
        "feature": "Memiliki sayap bersisik dengan pola dan warna beragam. Siklus hidupnya melalui metamorfosis sempurna.",
        "role": "Kupu-kupu dewasa dapat membantu penyerbukan saat mengunjungi bunga.",
        "use": "Keberadaannya dapat menjadi bagian dari pengamatan keanekaragaman hayati dan kondisi habitat.",
        "fact": "Tahap hidup kupu-kupu meliputi telur, larva (ulat), pupa, dan dewasa.",
    },
    "ladybugs": {
        "scientific": "Kumbang koksi (famili Coccinellidae)",
        "feature": "Banyak jenis memiliki tubuh membulat dengan pola bintik, tetapi warna dan coraknya beragam.",
        "role": "Banyak kumbang koksi memangsa kutu daun dan serangga kecil bertubuh lunak.",
        "use": "Beberapa jenis dimanfaatkan sebagai musuh alami untuk membantu pengendalian hama secara biologis.",
        "fact": "Larva kumbang koksi juga dapat menjadi predator; bentuknya berbeda dari kumbang dewasa.",
    },
    "dragonfly": {
        "scientific": "Ordo Odonata (capung)",
        "feature": "Memiliki mata majemuk besar, dua pasang sayap, dan kemampuan terbang yang lincah.",
        "role": "Capung dewasa memangsa berbagai serangga kecil, termasuk nyamuk dan serangga terbang lainnya.",
        "use": "Dapat membantu menekan sebagian populasi serangga dan menjadi indikator lingkungan perairan yang baik.",
        "fact": "Nimfa capung hidup di air sebelum berubah menjadi capung dewasa.",
    },
    "mantis": {
        "scientific": "Ordo Mantodea (belalang sembah)",
        "feature": "Kaki depan berduri dan terlipat seperti posisi berdoa, digunakan untuk menangkap mangsa.",
        "role": "Predator penyergap yang memangsa berbagai serangga.",
        "use": "Merupakan bagian dari predator alami di agroekosistem, meskipun tidak memilih mangsa hama saja.",
        "fact": "Belalang sembah biasanya mengandalkan kamuflase dan menunggu mangsa mendekat.",
    },
    "beetle": {
        "scientific": "Ordo Coleoptera (kumbang)",
        "feature": "Ciri umum kumbang adalah sayap depan yang mengeras menjadi elitra untuk melindungi sayap belakang.",
        "role": "Peran kumbang sangat beragam: ada yang menjadi hama tanaman, predator, pengurai, atau penyerbuk.",
        "use": "Identifikasi hingga tingkat spesies penting sebelum menentukan tindakan pengendalian atau pemanfaatannya.",
        "fact": "Coleoptera merupakan salah satu ordo serangga dengan jumlah spesies yang sangat besar.",
    },
    "caterpillar": {
        "scientific": "Larva dari ordo Lepidoptera",
        "feature": "Tubuh lunak dan beruas, umumnya memiliki kaki semu untuk bergerak dan mencengkeram daun.",
        "role": "Sebagian ulat memakan daun atau bagian tanaman sehingga dapat menjadi hama; sebagian lain memiliki tanaman inang khusus.",
        "use": "Pemantauan ulat dan gejala kerusakan daun membantu menentukan waktu pengendalian yang tepat.",
        "fact": "Ulat adalah tahap larva kupu-kupu atau ngengat, bukan kelompok serangga dewasa yang terpisah.",
    },
    "grasshopper": {
        "scientific": "Kelompok belalang dalam ordo Orthoptera",
        "feature": "Kaki belakang umumnya kuat dan panjang untuk melompat; beberapa jenis memiliki sayap.",
        "role": "Sebagian spesies memakan daun dan dapat menyebabkan kerusakan tanaman ketika populasinya tinggi.",
        "use": "Pengamatan jumlah individu dan tingkat kerusakan tanaman dapat membantu pemantauan hama.",
        "fact": "Tidak semua belalang menyebabkan kerusakan berat; dampaknya bergantung pada jenis dan kepadatan populasinya.",
    },
    "moth": {
        "scientific": "Ordo Lepidoptera (ngengat)",
        "feature": "Umumnya aktif pada malam hari, tetapi ada juga ngengat yang aktif siang hari.",
        "role": "Peran ekologisnya beragam. Larva beberapa jenis memakan tanaman dan dapat menjadi hama pertanian.",
        "use": "Pengenalan ngengat dan larvanya membantu petani mengenali jenis yang berpotensi merusak tanaman.",
        "fact": "Ngengat dan kupu-kupu sama-sama termasuk ordo Lepidoptera.",
    },
    "fly": {
        "scientific": "Ordo Diptera (lalat)",
        "feature": "Lalat sejati memiliki satu pasang sayap fungsional; sepasang lainnya berubah menjadi halter untuk keseimbangan.",
        "role": "Kelompok lalat sangat beragam: ada yang menjadi hama, pengurai, predator, atau penyerbuk.",
        "use": "Identifikasi jenis lalat penting karena pengelolaan lalat buah berbeda dari lalat predator atau pengurai.",
        "fact": "Tidak semua serangga yang sehari-hari disebut 'lalat' memiliki peran ekologis yang sama.",
    },
}


def _sample_image(cls):
    folder = C.SPLIT_DIR / "test" / cls
    if not folder.is_dir():
        folder = C.SPLIT_DIR / "train" / cls
    files = sorted(folder.glob("*.jpg")) if folder.is_dir() else []
    return str(files[0]) if files else None


def _suara(cls):
    """Putar rekaman asli dari assets/sounds/<kelas>.mp3 (kredit opsional di <kelas>.txt)."""
    folder = C.ROOT / "assets" / "sounds"
    berkas = folder / f"{cls}.mp3"
    if berkas.exists():
        st.caption("🔊 Suara asli")
        st.audio(str(berkas), format="audio/mpeg")
        kredit = folder / f"{cls}.txt"
        if kredit.exists():
            st.caption("Sumber: " + kredit.read_text(encoding="utf-8").strip())
    elif cls in ("butterfly", "caterpillar", "ladybugs", "moth", "mantis", "dragonfly"):
        st.caption("🔇 Umumnya tidak punya suara khas yang mudah didengar.")
    else:
        st.caption("Rekaman suara belum ditambahkan.")


def _detail(info):
    """Kartu indeks bergaris, seperti catatan peneliti."""
    bagian = (("Peran di lahan", "role"), ("Manfaat dan pemanfaatan", "use"), ("Catatan menarik", "fact"))
    isi = "".join(
        f'<div style="margin-top:1.6rem"><span style="font:italic 700 1.05rem var(--serif);color:#A94B2C;'
        f'border-bottom:2px solid #A94B2C">{judul}</span>'
        f'<div style="line-height:1.6rem;color:#26241F">{info.get(kunci, "Informasi belum tersedia.")}</div></div>'
        for judul, kunci in bagian)
    return ('<div style="background:repeating-linear-gradient(#FBF5E4 0 1.55rem,#D9CDAE 1.55rem 1.6rem);'
            'border-left:3px double #A94B2C;padding:0 1.1rem 1.6rem 1.2rem;box-shadow:0 8px 20px rgba(0,0,0,.22);'
            f'transform:rotate(-.5deg);margin:.4rem .2rem 1rem">{isi}</div>')


def render():
    header(
        "Pusat pengetahuan",
        "Ensiklopedia Serangga",
        "Kenali karakteristik, keunikan, dan peran 10 kelompok serangga dalam ekosistem pertanian.",
    )
    st.markdown(
        "Materi ini menjadi pendamping fitur klasifikasi: hasil model memberi label gambar, "
        "sedangkan ensiklopedia membantu memahami konteks biologisnya."
    )

    roles = ["Semua peran", "Penyerbuk", "Predator hama", "Hama"]
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    query = c1.text_input("Cari serangga", placeholder="Contoh: lebah, predator, penyerbukan…", key="encyclopedia_search")
    role_filter = c2.selectbox("Filter peran", roles, key="encyclopedia_role")

    filtered = []
    q = query.strip().lower()
    for cls in C.CLASSES:
        info = INFO.get(cls, {})
        name = C.ID_NAMES.get(cls, cls)
        role = C.ROLES.get(cls, "")
        haystack = " ".join([cls, name, role, *info.values()]).lower()
        if role_filter != "Semua peran" and role != role_filter:
            continue
        if q and q not in haystack:
            continue
        filtered.append(cls)

    st.caption(f"Menampilkan {len(filtered)} dari {len(C.CLASSES)} kelompok serangga")
    if not filtered:
        st.info("Tidak ada hasil. Coba kata kunci atau filter yang berbeda.")
        return

    for start in range(0, len(filtered), 2):
        cols = st.columns(2, gap="large")
        for col, cls in zip(cols, filtered[start:start + 2]):
            info = INFO.get(cls, {})
            role = C.ROLES.get(cls, "")
            with col:
                with st.container(border=True):
                    image_path = _sample_image(cls)
                    if image_path:
                        st.image(image_path, width="stretch")
                    st.markdown(f"### {C.ID_NAMES[cls]}")
                    st.markdown(chip(role, ROLE_CLASS.get(role, "")), unsafe_allow_html=True)
                    st.caption(f"Label dataset: `{cls}` · {info.get('scientific', 'Kelompok serangga')}")
                    st.write(info.get("feature", "Informasi karakteristik belum tersedia."))
                    _suara(cls)
                    with st.expander("Kenali lebih jauh", expanded=False):
                        st.markdown(_detail(info), unsafe_allow_html=True)

    st.divider()
    st.markdown("### Catatan penting")
    st.caption(
        "Kategori peran pada aplikasi mengikuti pengelompokan sederhana yang digunakan dalam proyek dan dataset. "
        "Nama kelas seperti kumbang, lalat, dan ngengat mencakup banyak spesies dengan peran berbeda. "
        "Karena dataset tidak mengidentifikasi spesies secara rinci, informasi di sini bersifat pengenalan umum, "
        "bukan diagnosis hama atau rekomendasi pestisida."
    )
