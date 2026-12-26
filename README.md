# Klasifikasi Citra Serangga Terkait Ekosistem Pertanian

Analisis perbandingan **CNN Baseline** dan **ResNet50** untuk mengenali 10 jenis serangga,
dilengkapi interpretasi **Grad-CAM** dan aplikasi web **Streamlit**.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](LINK_STREAMLIT_KAMU)

## Konteks akademik

- Mata kuliah: Machine Learning (Semester 7)
- Institusi: Universitas Muhammadiyah Malang
- Jenis tugas: Ujian Akhir Praktikum (UAP)
- Penyusun: Senyiur Putri Hallinda

## Ringkasan

Serangga di lahan pertanian punya peran berbeda: ada yang membantu penyerbukan, ada predator
alami hama, dan ada yang justru menjadi hama. Proyek ini melatih dua model untuk mengenali
10 kelompok serangga, lalu membandingkan keduanya dari sisi akurasi, kecenderungan overfitting,
dan jenis kesalahan yang dibuat. Grad-CAM dipakai untuk melihat bagian gambar yang dilihat model.

|                            | CNN Baseline  | ResNet50      |
| -------------------------- | ------------- | ------------- |
| Akurasi data test          | 68,35%        | **91,13%**    |
| Macro F1                   | 0,681         | **0,911**     |
| Akurasi train / validasi   | 76,1% / 68,1% | 96,0% / 91,5% |
| Selisih train dan validasi | 8,0%          | 4,5%          |
| Parameter                  | 4,85 juta     | 24,11 juta    |
| Waktu per gambar           | 27,0 ms       | 37,6 ms       |

## Dataset

- Sumber: [100 kinds of animals' dataset for recognition (ScienceDB)](https://www.scidb.cn/en/detail?dataSetId=e2ebd46cb1304a82bab54a8873cb3004#p2)
- Diambil 10 kelas dari 100 kelas hewan yang ada, dikelompokkan menurut perannya di lahan pertanian:

| Peran         | Kelas                                                                                     |
| ------------- | ----------------------------------------------------------------------------------------- |
| Penyerbuk     | bee (lebah), butterfly (kupu-kupu)                                                        |
| Predator hama | ladybugs (kumbang koksi), dragonfly (capung), mantis (belalang sembah)                    |
| Hama          | beetle (kumbang), caterpillar (ulat), grasshopper (belalang), moth (ngengat), fly (lalat) |

- Jumlah gambar valid: 3.901. Dua gambar duplikat dibuang, tidak ada gambar rusak.
- **Balance**: tiap kelas disamakan jadi 330 gambar (mengikuti mantis, kelas paling sedikit) dengan
  undersampling, sehingga total 3.300 gambar. Sebanyak 601 gambar tidak dipakai.
- Pembagian data: train 2.309, validasi 495, test 496 (sekitar 70/15/15, stratified).
- Augmentasi hanya untuk data train: flip, rotasi, crop-zoom, brightness, kontras, warna, dan blur
  ringan. Data train menjadi **10.000 gambar**. Data validasi dan test tetap gambar asli.
- Gambar di-resize ke 224×224. CNN dinormalisasi dengan dibagi 255, ResNet50 memakai preprocessing bawaannya.

![Distribusi kelas](reports/class_distribution.png)

## Arsitektur model

**CNN Baseline** (dilatih dari nol)

```
Input 224×224×3 → augmentasi acak (flip, rotasi, zoom, geser, kontras; hanya saat training)
→ Rescaling (1/255)
4 blok [Conv → BatchNorm → ReLU → MaxPool → SpatialDropout 0,1]  (32 → 64 → 128 → 256 filter)
Conv 512 → BatchNorm → ReLU
GlobalAveragePooling → Dense 256 → Dropout 0,5 → Dense 10 (softmax)
```

Optimizer AdamW (weight decay 0,01), label smoothing 0,1, learning rate 0,001, dan early stopping.
CNN dipakai sebagai pembanding: ia belajar semua fitur dari data sendiri.

**ResNet50** (transfer learning dari ImageNet)

```
Input 224×224×3 → preprocessing ResNet50
ResNet50 (tanpa lapisan klasifikasi bawaan)
GlobalAveragePooling → Dense 256 → Dropout 0,4 → Dense 10 (softmax)
```

Fase 1: backbone dibekukan, hanya kepala klasifikasi yang dilatih (learning rate 1e-3).
Fase 2: 30 layer terakhir dibuka untuk fine-tuning (learning rate 1e-5), lapisan BatchNorm tetap beku.
Seperti CNN, model ini memakai augmentasi acak di dalam model (hanya aktif saat training) dan label smoothing 0,1
supaya tidak terlalu menghafal data latih. Transfer learning dipilih karena data tidak terlalu banyak, dan fitur ImageNet bisa dipakai ulang.

## Hasil

### Kurva training

| CNN Baseline                    | ResNet50                                  |
| ------------------------------- | ----------------------------------------- |
| ![CNN](reports/history_cnn.png) | ![ResNet50](reports/history_resnet50.png) |

Kedua model **tidak overfitting** (selisih akurasi train dan validasi di bawah 10%) dan tidak underfitting.

### Performa per kelas (data test)

| Kelas       | CNN: Precision / Recall / F1 | ResNet50: Precision / Recall / F1 |
| ----------- | ---------------------------- | --------------------------------- |
| bee         | 0,74 / 0,69 / 0,72           | 0,92 / 0,90 / 0,91                |
| beetle      | 0,67 / 0,65 / 0,66           | 0,90 / 0,96 / 0,93                |
| butterfly   | 0,75 / 0,86 / 0,80           | 0,91 / 0,96 / 0,93                |
| caterpillar | 0,48 / 0,76 / 0,59           | 0,81 / 0,86 / 0,84                |
| dragonfly   | 0,82 / 0,80 / 0,81           | 0,94 / 0,94 / 0,94                |
| fly         | 0,59 / 0,73 / 0,65           | 0,96 / 0,96 / 0,96                |
| grasshopper | 0,84 / 0,42 / 0,56           | 0,94 / 0,88 / 0,91                |
| ladybugs    | 0,86 / 0,86 / 0,86           | 0,92 / 0,96 / 0,94                |
| mantis      | 0,68 / 0,55 / 0,61           | 0,98 / 0,86 / 0,91                |
| moth        | 0,61 / 0,50 / 0,55           | 0,86 / 0,84 / 0,85                |

### Confusion matrix

| CNN Baseline                      | ResNet50                                    |
| --------------------------------- | ------------------------------------------- |
| ![CNN](reports/confusion_cnn.png) | ![ResNet50](reports/confusion_resnet50.png) |

## Analisis kesalahan

|                             | CNN Baseline | ResNet50    |
| --------------------------- | ------------ | ----------- |
| Salah prediksi              | 157 dari 496 | 44 dari 496 |
| Tertukar di peran yang sama | 58           | 14          |
| Tertukar antar peran        | 99           | 30          |

Pasangan yang paling sering tertukar:

| CNN Baseline              | Jumlah | ResNet50                  | Jumlah |
| ------------------------- | ------ | ------------------------- | ------ |
| grasshopper → caterpillar | 12     | mantis → caterpillar      | 3      |
| grasshopper → mantis      | 11     | grasshopper → caterpillar | 3      |
| mantis → caterpillar      | 8      | mantis → moth             | 3      |
| beetle → fly              | 7      | caterpillar → butterfly   | 2      |
| moth → butterfly          | 7      | beetle → grasshopper      | 2      |

Catatan:

- Belalang (grasshopper) paling sulit bagi CNN (recall 42%): bentuknya langsing dan warnanya sering menyatu dengan latar daun, sehingga mirip belalang sembah dan ulat.
- Ngengat dan kupu-kupu, serta ulat dan kupu-kupu, saling tertukar karena ulat adalah fase larva dari keduanya.
- ResNet50 jauh lebih sedikit salah, tetapi pola kesalahannya mirip: kelas dengan bentuk atau warna serupa.
- Label peran (hama, penyerbuk, predator) adalah penyederhanaan. Sebagian kumbang dan lalat bisa bermanfaat.
- Kelas yang dipakai sebenarnya kelompok serangga (misalnya "lalat"), bukan satu spesies.

| Contoh gambar salah (ResNet50)               | Grad-CAM pada kesalahan (ResNet50)               |
| -------------------------------------------- | ------------------------------------------------ |
| ![Salah](reports/misclassified_resnet50.png) | ![Grad-CAM](reports/gradcam_errors_resnet50.png) |

## Fitur aplikasi

- **Klasifikasi**: unggah gambar atau ambil gambar acak dari data test, bandingkan CNN dan ResNet50, lihat grafik 5 keyakinan teratas dan Grad-CAM.
- **Performa model**: tabel metrik, kurva training, dan confusion matrix.
- **Analisis kesalahan**: pasangan kelas yang tertukar, kesalahan per peran ekologis, dan Grad-CAM pada gambar yang salah.
- **Adu tebak**: pengguna menebak jenis serangga dari foto test (tiga tingkat kesulitan), lalu dibandingkan dengan jawaban CNN dan ResNet50.
- **Mode terang dan gelap**: tombol di kanan atas tiap halaman.
- **Dataset**: jumlah gambar per kelas dan peran tiap kelas.

Keterbatasan: model hanya mengenal 10 kelas. Gambar serangga lain (misalnya semut) tetap akan
dipaksa masuk ke salah satu dari 10 kelas.

## Instalasi

Butuh Python 3.10 sampai 3.12 dan [PDM](https://pdm-project.org).

```bash
git clone https://github.com/hallindaputrii/AgriInsect-Vision
cd AgriInsect-Vision
pip install pdm
pdm install
```

File model memakai Git LFS. Jalankan `git lfs install` sebelum clone, supaya `model/**/*.keras` ikut terunduh.

## Cara menjalankan

Aplikasi:

```bash
pdm run app
```

Membuat ulang model dari awal (butuh dataset di `data/raw/Animal/`, dan sebaiknya GPU):

| Langkah                                             | Perintah           |
| --------------------------------------------------- | ------------------ |
| Bersihkan data, balance, split                      | `pdm run prepare`  |
| Augmentasi data train                               | `pdm run augment`  |
| Latih model (`--model cnn` atau `--model resnet50`) | `pdm run train`    |
| Evaluasi, error analysis, Grad-CAM                  | `pdm run evaluate` |
| Cek jumlah gambar per kelas                         | `pdm run check`    |
| Semua langkah sekaligus (prepare sampai evaluate)   | `pdm run all`      |

Langkah training yang sama juga ada per cell di `notebooks/`.

## Struktur proyek

```
├── model/
│   ├── cnn/cnn.keras
│   └── resnet50/resnet50.keras
├── src/
│   ├── app.py              # aplikasi Streamlit
│   ├── views/              # beranda, klasifikasi, performa, analisis kesalahan, adu tebak, dataset
│   ├── pipeline/           # prepare_data, augment, train, evaluate
│   └── utils/              # config, model_utils, gradcam, ui
├── notebooks/              # training_cnn.ipynb, training_resnet50.ipynb
├── assets/styles.css
├── reports/                # grafik dan tabel hasil evaluasi
├── data/                   # dataset (tidak di-upload)
├── streamlit_app.py        # titik masuk untuk Streamlit Cloud
├── pyproject.toml          # konfigurasi PDM
├── pdm.lock
├── requirements.txt
└── README.md
```

## Teknologi

Python, TensorFlow/Keras, scikit-learn, OpenCV, Pandas, Matplotlib, Streamlit, PDM.

## Referensi

- He, K., et al. (2016). _Deep Residual Learning for Image Recognition_. CVPR.
- Selvaraju, R. R., et al. (2017). _Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization_. ICCV.
- Abadi, M., et al. (2016). _TensorFlow: Large-Scale Machine Learning on Heterogeneous Systems_.
- Dataset: 100 kinds of animals' dataset for recognition, ScienceDB.
