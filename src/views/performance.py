"""Performa model: hanya membaca laporan yang sudah tersedia."""
import math
import pandas as pd
import streamlit as st
from src.utils import config as C
from src.utils.ui import header

def _fmt(value, digits=3, suffix=""):
    try:
        x = float(value)
        if not math.isfinite(x):
            return "—"
        return f"{x:.{digits}f}".replace(".", ",") + suffix
    except (TypeError, ValueError):
        return "—"

def _accuracy(value):
    try:
        x = float(value)
        if not math.isfinite(x):
            return None
        return min(1.0, max(0.0, x))
    except (TypeError, ValueError):
        return None

def _per_kelas():
    """Precision, recall, dan F1 per kelas dari classification_report_<model>.txt."""
    st.markdown("### Metrik per kelas")
    tabs = st.tabs(list(C.MODEL_LABELS.values()))
    for tab, kind in zip(tabs, C.MODEL_LABELS):
        with tab:
            p = C.REPORT_DIR / f"classification_report_{kind}.txt"
            if not p.exists():
                st.caption(f"{p.name} belum tersedia.")
                continue
            baris = [b.split() for b in p.read_text().splitlines()]
            data = [{"Kelas": C.ID_NAMES[b[0]], "Precision": float(b[1]), "Recall": float(b[2]),
                     "F1-score": float(b[3]), "Jumlah": int(b[4])}
                    for b in baris if len(b) == 5 and b[0] in C.CLASSES]
            kolom = {k: st.column_config.ProgressColumn(k, min_value=0.0, max_value=1.0, format="%.3f")
                     for k in ("Precision", "Recall", "F1-score")}
            st.dataframe(pd.DataFrame(data), hide_index=True, width="stretch", column_config=kolom)


def render():
    header(
        "Evaluasi model", "Performa Model",
        "Ringkasan hasil pengujian CNN Baseline dan ResNet50 berdasarkan laporan yang sudah tersimpan."
    )
    path = C.REPORT_DIR / "model_comparison.csv"
    if not path.exists():
        st.warning("Laporan model_comparison.csv belum ditemukan. Halaman ini hanya membaca laporan; tidak menjalankan evaluasi otomatis.")
        return
    df = pd.read_csv(path)
    if df.empty:
        st.warning("Laporan perbandingan model kosong.")
        return

    name_col = "model" if "model" in df.columns else df.columns[0]
    records = [(str(row[name_col]), row) for _, row in df.iterrows()]

    if {"test_accuracy", "macro_f1"} <= set(df.columns) and df["test_accuracy"].notna().any():
        top = df.loc[df["test_accuracy"].idxmax()]
        st.success(f"Model terbaik: **{top[name_col]}**, akurasi test {_fmt(top['test_accuracy'] * 100, 1, '%')} "
                   f"dan macro F1 {_fmt(top['macro_f1'])}.", icon="🏆")

    st.markdown("### Ringkasan performa")
    cards = st.columns(len(records), gap="large")
    for col, (name, row) in zip(cards, records):
        with col:
            st.markdown(f"#### {name}")
            acc = _accuracy(row.get("test_accuracy"))
            st.metric("Akurasi test", f"{acc*100:.1f}%".replace(".", ",") if acc is not None else "—")
            m1, m2 = st.columns(2)
            with m1:
                st.metric("Macro F1", _fmt(row.get("macro_f1")))
            with m2:
                st.metric("Weighted F1", _fmt(row.get("weighted_f1")))
            m3, m4 = st.columns(2)
            with m3:
                st.metric("Waktu/gambar", _fmt(row.get("ms_per_image"), 1, " ms"))
            with m4:
                st.metric("Parameter", _fmt(row.get("parameters"), 0))
            gap = row.get("train_val_gap")
            try:
                gap = float(gap)
                if math.isfinite(gap):
                    st.caption(f"Gap train-validasi: {gap*100:.2f}%".replace(".", ","))
                else:
                    st.caption("Gap train-validasi: belum tersedia")
            except (TypeError, ValueError):
                st.caption("Gap train-validasi: belum tersedia")

    st.markdown("### Perbandingan akurasi test")
    bars = ""
    for name, row in records:
        acc = _accuracy(row.get("test_accuracy"))
        teks = f"{acc*100:.1f}%".replace(".", ",") if acc is not None else "belum tersedia"
        bars += (f'<div><div class="accuracy-label"><span>{name}</span><strong>{teks}</strong></div>'
                 f'<div class="accuracy-track"><div class="accuracy-fill" style="width:{(acc or 0)*100:.1f}%">'
                 '</div></div></div>')
    st.markdown(f'<div class="accuracy-panel">{bars}</div>', unsafe_allow_html=True)

    st.markdown("### Detail metrik")
    preferred = [
        "model", "test_accuracy", "macro_f1", "weighted_f1",
        "train_acc_best_epoch", "val_acc_best_epoch", "train_val_gap",
        "parameters", "ms_per_image"
    ]
    cols = [c for c in preferred if c in df.columns]
    detail = df[cols].copy() if cols else df.copy()
    detail = detail.dropna(axis=1, how="all")  # kolom tanpa data tidak ditampilkan
    detail = detail.rename(columns={
        "model": "Model", "test_accuracy": "Akurasi test",
        "macro_f1": "Macro F1", "weighted_f1": "Weighted F1",
        "train_acc_best_epoch": "Akurasi train terbaik",
        "val_acc_best_epoch": "Akurasi validasi terbaik",
        "train_val_gap": "Gap train-validasi",
        "parameters": "Parameter", "ms_per_image": "Waktu/gambar (ms)"
    })
    detail = detail.astype(object).where(pd.notna(detail), "—")
    st.dataframe(detail, hide_index=True, width="stretch")

    _per_kelas()

    st.markdown("### Kurva training")
    left, right = st.columns(2, gap="large")
    for col, title, filename in [
        (left, "CNN Baseline", "history_cnn.png"),
        (right, "ResNet50", "history_resnet50.png"),
    ]:
        with col:
            st.markdown(f"**{title}**")
            p = C.REPORT_DIR / filename
            if p.exists():
                st.image(str(p), width="stretch")
            else:
                st.caption(f"{filename} belum tersedia di folder reports.")

    st.markdown("### Confusion matrix")
    t1, t2 = st.tabs(["CNN Baseline", "ResNet50"])
    with t1:
        p = C.REPORT_DIR / "confusion_cnn.png"
        if p.exists():
            st.image(str(p), width="stretch")
        else:
            st.caption("Confusion matrix CNN belum tersedia.")
    with t2:
        p = C.REPORT_DIR / "confusion_resnet50.png"
        if p.exists():
            st.image(str(p), width="stretch")
        else:
            st.caption("Confusion matrix ResNet50 belum tersedia.")
    with st.expander("Lihat laporan mentah"):
        st.dataframe(df.dropna(axis=1, how="all"), hide_index=True, width="stretch")
