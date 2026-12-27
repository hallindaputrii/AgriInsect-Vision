# Klasifikasi Citra Serangga di Lahan Pertanian Menggunakan CNN Baseline dan ResNet50 dengan Interpretasi Grad-CAM

Proyek Ujian Akhir Praktikum Machine Learning, Informatika, Universitas Muhammadiyah Malang.

[![Buka di Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://agriinsect-vision-fbgxuqor78acnjcqkfh8pk.streamlit.app/)

**Live demo:** https://agriinsect-vision-fbgxuqor78acnjcqkfh8pk.streamlit.app/

## Daftar Isi

- [Deskripsi Proyek](#deskripsi-proyek)
- [Latar Belakang dan Tujuan](#latar-belakang-dan-tujuan)
- [Dataset](#dataset)
- [Sepuluh Kelas Serangga](#sepuluh-kelas-serangga)
- [Preprocessing dan Augmentasi](#preprocessing-dan-augmentasi)
- [Alur Pengerjaan](#alur-pengerjaan)
- [Teknologi](#teknologi)
- [Model](#model)
- [Hasil dan Analisis](#hasil-dan-analisis)
- [Grad-CAM](#grad-cam)
- [Fitur Aplikasi](#fitur-aplikasi)
- [Cara Menggunakan Aplikasi](#cara-menggunakan-aplikasi)
- [Instalasi dan Menjalankan](#instalasi-dan-menjalankan)
- [Live Demo](#live-demo)
- [Struktur Folder](#struktur-folder)

## Deskripsi Proyek

Aplikasi web untuk mengenali 10 kelompok serangga dari foto dan menampilkan perannya di lahan pertanian. Dua model dibandingkan, yaitu CNN yang dilatih dari nol dan ResNet50 dengan transfer learning. Grad-CAM dipakai untuk melihat bagian gambar yang memengaruhi prediksi.

## Latar Belakang dan Tujuan

Di lahan pertanian, tidak semua serangga merugikan. Ada yang membantu penyerbukan, ada yang memangsa hama, dan ada yang merusak tanaman. Kalau salah mengenali, serangga yang bermanfaat bisa ikut dibasmi.

Tujuan proyek ini:

1. Membangun model klasifikasi citra untuk 10 kelompok serangga.
2. Membandingkan performa CNN Baseline dan ResNet50.
3. Menjelaskan prediksi model dengan Grad-CAM.
4. Menyajikan hasilnya dalam aplikasi web yang mudah dipakai.

## Dataset

Sumber: _100 kinds of animals' dataset for recognition_ (ScienceDB), (https://www.scidb.cn/en/detail?dataSetId=e2ebd46cb1304a82bab54a8873cb3004#p2). Dari dataset tersebut diambil 10 kelas serangga, total **3.930 gambar**.

Data dibagi 70% train, 15% validasi, dan 15% test (590 gambar). Jumlah per kelas tidak disamakan, berkisar 350 sampai 439 gambar.

![Distribusi kelas](reports/class_distribution.png)

| Keterangan           | Isi                   |
| -------------------- | --------------------- |
| Jenis data           | Citra (foto serangga) |
| Jumlah kelas         | 10                    |
| Total gambar         | 3.930                 |
| Format               | gambar berwarna (RGB) |
| Ukuran masukan model | 224 x 224 piksel      |

### Contoh Gambar Dataset

![Contoh dataset](reports/contoh_dataset.png)

## Sepuluh Kelas Serangga

| No  | Label       | Nama            | Peran         | Jumlah gambar |
| --- | ----------- | --------------- | ------------- | ------------- |
| 1   | bee         | Lebah           | Penyerbuk     | 425           |
| 2   | beetle      | Kumbang         | Hama          | 366           |
| 3   | butterfly   | Kupu-kupu       | Penyerbuk     | 425           |
| 4   | caterpillar | Ulat            | Hama          | 384           |
| 5   | dragonfly   | Capung          | Predator hama | 439           |
| 6   | fly         | Lalat           | Hama          | 358           |
| 7   | grasshopper | Belalang        | Hama          | 374           |
| 8   | ladybugs    | Kumbang koksi   | Predator hama | 396           |
| 9   | mantis      | Belalang sembah | Predator hama | 350           |
| 10  | moth        | Ngengat         | Hama          | 413           |

Pengelompokan peran ini disederhanakan. Kumbang dan lalat, misalnya, punya banyak spesies dengan peran berbeda.

## Preprocessing dan Augmentasi

**Preprocessing**

1. File rusak dan duplikat persis (dicek dengan MD5) disaring. Pada dataset ini tidak ditemukan keduanya.
2. Gambar diubah ke RGB, dan sisi terpanjangnya diperkecil maksimal 512 piksel.
3. Data dibagi secara stratified: 70% train, 15% validasi, 15% test (590 gambar).
4. Saat masuk model, gambar diubah ke 224 x 224 piksel. Penyesuaian khusus ResNet50 sudah ada di dalam model.

**Augmentasi** hanya untuk data train, sampai 1.000 gambar per kelas (total 10.000). Rasio data asli dan tambahan sekitar 1 : 2,6, masih di bawah batas 1 : 4.

| Teknik            | Nilai                 |
| ----------------- | --------------------- |
| Flip horizontal   | peluang 50%           |
| Rotasi            | -25 sampai 25 derajat |
| Crop-zoom         | skala 0,65 sampai 1,0 |
| Kecerahan         | 0,7 sampai 1,3        |
| Kontras dan warna | 0,8 sampai 1,2        |
| Gaussian blur     | peluang 20%           |

### Pembagian Data per Kelas

| Kelas       | Gambar awal | Train asli | Augmentasi | Train akhir | Validasi | Test    |
| ----------- | ----------- | ---------- | ---------- | ----------- | -------- | ------- |
| bee         | 425         | 297        | 703        | 1000        | 64       | 64      |
| beetle      | 366         | 256        | 744        | 1000        | 55       | 55      |
| butterfly   | 425         | 297        | 703        | 1000        | 64       | 64      |
| caterpillar | 384         | 269        | 731        | 1000        | 58       | 57      |
| dragonfly   | 439         | 307        | 693        | 1000        | 66       | 66      |
| fly         | 358         | 251        | 749        | 1000        | 53       | 54      |
| grasshopper | 374         | 262        | 738        | 1000        | 56       | 56      |
| ladybugs    | 396         | 277        | 723        | 1000        | 60       | 59      |
| mantis      | 350         | 245        | 755        | 1000        | 52       | 53      |
| moth        | 413         | 289        | 711        | 1000        | 62       | 62      |
| **Total**   | **3930**    | **2750**   | **7250**   | **10000**   | **590**  | **590** |

## Alur Pengerjaan

1. Mengambil 10 kelas serangga dari dataset.
2. Membersihkan data dan membaginya menjadi train, validasi, dan test.
3. Augmentasi data train.
4. Melatih CNN Baseline dan ResNet50 di Google Colab.
5. Evaluasi pada data test dan analisis kesalahan.
6. Membuat aplikasi Streamlit dan mengunggahnya ke Streamlit Community Cloud.

## Teknologi

| Bagian              | Yang dipakai             |
| ------------------- | ------------------------ |
| Bahasa              | Python 3.12              |
| Model               | TensorFlow dan Keras     |
| Olah data           | NumPy, pandas, Pillow    |
| Evaluasi dan grafik | scikit-learn, Matplotlib |
| Grad-CAM            | TensorFlow dan OpenCV    |
| Aplikasi web        | Streamlit                |

## Model

Kedua model dilatih di Google Colab (GPU T4). CNN yang dipakai dilatih di `notebooks/latih_cnn_colab.ipynb`, dan ResNet50 di `notebooks/latih_resnet_colab.ipynb`. `notebooks/UAP_Semester7.ipynb` berisi percobaan awal.

### CNN Baseline

Empat blok konvolusi (Conv, BatchNorm, ReLU), Global Average Pooling, Dense 256, dropout 0,5, dan softmax 10 kelas. Total 1,24 juta parameter.

Dropout spasial 0,1 dipasang di tiap blok. Saat training gambar diberi flip, pergeseran, rotasi, zoom, dan perubahan kontras acak, dengan label smoothing 0,05 dan optimizer AdamW (weight decay 0,01).

Learning rate awal 0,001, maksimal 60 epoch, EarlyStopping patience 12, dan ReduceLROnPlateau patience 5. Training berjalan penuh 60 epoch, dan yang dipakai adalah bobot dengan `val_loss` terbaik, yaitu dari epoch 50.

### ResNet50

Backbone ResNet50 pretrained ImageNet, Global Average Pooling, Dense 256 (L2 0,0001), dropout 0,6, dan softmax 10 kelas. Total 24,1 juta parameter.

Training dua fase: pertama hanya lapisan klasifikasi (learning rate 0,001, maksimal 12 epoch), lalu fine-tuning 20 layer terakhir (learning rate 0,00001, maksimal 15 epoch) dengan BatchNorm tetap dibekukan. Dipakai augmentasi acak saat training, label smoothing 0,1, AdamW (weight decay 0,02), EarlyStopping patience 5, dan ReduceLROnPlateau patience 2. Bobot terbaik berasal dari epoch 27.

## Hasil dan Analisis

| Model        | Akurasi test | Macro F1  | Akurasi train | Akurasi validasi | Selisih |
| ------------ | ------------ | --------- | ------------- | ---------------- | ------- |
| CNN Baseline | 83,05%       | 0,831     | 95,38%        | 83,90%           | 11,48%  |
| ResNet50     | **98,47%**   | **0,985** | 99,97%        | 96,61%           | 3,36%   |

### Kurva Training

![Kurva CNN](reports/history_cnn.png)
![Kurva ResNet50](reports/history_resnet50.png)

Akurasi train kedua model di tabel dihitung pada data train tanpa augmentasi tambahan. Angka selama training lebih rendah karena gambar diacak dan dropout aktif.

CNN masih mengalami **overfitting**, dengan selisih train dan validasi 11,48 poin. Model CNN sebelumnya selisihnya 15,18 poin, jadi overfitting berkurang dengan akurasi test turun dari 84,41% ke 83,05%.

Pada ResNet50, validation loss turun terus mengikuti train loss sampai epoch terakhir, dan selisih akurasinya 3,36 poin. Train loss berada di sekitar 0,6 karena label smoothing, bukan karena model belum belajar.

### F1-score per Kelas

| Kelas       | CNN   | ResNet50 |
| ----------- | ----- | -------- |
| bee         | 0,870 | 1,000    |
| beetle      | 0,824 | 0,981    |
| butterfly   | 0,909 | 0,984    |
| caterpillar | 0,786 | 1,000    |
| dragonfly   | 0,879 | 0,985    |
| fly         | 0,808 | 0,972    |
| grasshopper | 0,698 | 0,982    |
| ladybugs    | 0,920 | 0,967    |
| mantis      | 0,824 | 0,981    |
| moth        | 0,787 | 0,992    |

### Confusion Matrix

![Confusion matrix CNN](reports/confusion_cnn.png)
![Confusion matrix ResNet50](reports/confusion_resnet50.png)

### Analisis Kesalahan

CNN salah pada 100 dari 590 gambar. Kesalahan terbanyak adalah mantis jadi grasshopper (8 gambar), bee jadi grasshopper (7), fly jadi beetle (7), dan moth jadi grasshopper (6). Kelas grasshopper paling lemah (F1 0,698). Sebanyak 64 kesalahan terjadi antar kelompok peran, sehingga bisa membuat pengguna salah menilai apakah serangga itu merugikan.

ResNet50 hanya salah pada 9 dari 590 gambar, 6 di antaranya antar kelompok peran. Yang paling sering adalah butterfly jadi ladybugs (2 gambar).

Untuk pemakaian di aplikasi, ResNet50 adalah pilihan yang lebih baik. CNN jauh lebih kecil, tetapi akurasinya tertinggal sekitar 15 poin.

**Keterbatasan:** model selalu memilih salah satu dari 10 kelas, termasuk untuk foto yang bukan serangga. Hasilnya juga tidak sampai tingkat spesies.

### Ringkasan Perbandingan

| Aspek                   | CNN Baseline       | ResNet50                   |
| ----------------------- | ------------------ | -------------------------- |
| Cara latih              | dari nol           | transfer learning ImageNet |
| Jumlah parameter        | 1.243.498          | 24.114.826                 |
| Epoch                   | 60 (terbaik ke-50) | 27 (terbaik ke-27)         |
| Precision (macro)       | 0,841              | 0,985                      |
| Recall (macro)          | 0,829              | 0,984                      |
| F1-score (macro)        | 0,831              | 0,985                      |
| Salah prediksi dari 590 | 100                | 9                          |

### Kesimpulan

ResNet50 dipilih sebagai model terbaik. Akurasinya 98,47%, lebih tinggi sekitar 15 poin dibanding CNN, dan selisih train-validasinya lebih kecil. CNN jauh lebih ringan, tetapi masih overfitting.

### Saran Pengembangan

- Memeriksa ulang dataset, karena ada gambar yang objeknya sangat kecil atau berupa ilustrasi.
- Menambah data asli yang lebih beragam.
- Menambahkan penolakan untuk foto yang bukan serangga.

## Grad-CAM

Grad-CAM menunjukkan area gambar yang paling memengaruhi prediksi. Gradien skor kelas dihitung terhadap feature map terakhir dari backbone, lalu hasilnya ditumpuk sebagai peta warna di atas gambar asli. Merah berarti pengaruhnya besar, biru berarti kecil.

**Prediksi benar**

![Grad-CAM benar CNN](reports/gradcam_per_class_cnn.png)
![Grad-CAM benar ResNet50](reports/gradcam_per_class_resnet50.png)

**Prediksi salah**

![Grad-CAM salah CNN](reports/gradcam_errors_cnn.png)
![Grad-CAM salah ResNet50](reports/gradcam_errors_resnet50.png)

Grad-CAM membantu memeriksa apakah model melihat tubuh serangga atau justru latarnya. Peta ini hanya petunjuk, bukan bukti bahwa prediksinya benar.

## Fitur Aplikasi

- **Klasifikasi**: unggah atau pilih gambar, bandingkan CNN dan ResNet50, lihat peluang tiap kelas dan Grad-CAM.
- **Performa model**: tabel metrik, metrik per kelas, kurva training, dan confusion matrix.
- **Analisis kesalahan**: pasangan kelas yang tertukar, kesalahan per kelompok peran, dan Grad-CAM.
- **Ensiklopedia**: ciri dan peran 10 kelompok serangga.
- **Dataset**: jumlah gambar per kelas dan hasil augmentasi.
- **Layar tunggu interaktif** selama prediksi berjalan.
- **Tema terang dan gelap** lewat menu Settings.

## Cara Menggunakan Aplikasi

1. Buka link live demo, lalu pilih menu **Klasifikasi**.
2. Unggah foto, ambil foto, atau pilih gambar dari data test.
3. Pilih model: CNN Baseline, ResNet50, atau bandingkan keduanya.
4. Lihat hasil prediksi, keyakinan model, dan Grad-CAM.

Di HP, untuk memakai kamera belakang pilih unggah gambar lalu pilih Kamera.

## Instalasi dan Menjalankan

Butuh Python 3.10 sampai 3.12 dan PDM.

```bash
git lfs install
git clone https://github.com/hallindaputrii/AgriInsect-Vision.git
cd AgriInsect-Vision
pip install pdm
pdm install
pdm run app
```

Aplikasi terbuka di `http://localhost:8501`.

Untuk mengulang proses dari awal, letakkan dataset di `data/raw/Animal/`, lalu jalankan `pdm run prepare`, `pdm run augment`, `pdm run train`, dan `pdm run evaluate`. Perintah `train` akan menimpa model yang ada.

## Live Demo

Aplikasi bisa dicoba langsung tanpa instalasi: **[AgriInsect Vision](https://agriinsect-vision-fbgxuqor78acnjcqkfh8pk.streamlit.app/)**

- Repository: https://github.com/hallindaputrii/AgriInsect-Vision
- Dataset: ISI_LINK_DATASET

## Struktur Folder

```
uap_serangga/
├── .streamlit/
│   └── config.toml            # tema terang/gelap dan pengaturan server
├── assets/
│   ├── sounds/                # rekaman suara serangga
│   └── styles.css
├── data/
│   ├── raw/Animal/            # dataset asli, satu folder per kelas
│   ├── split/                 # train, val, test
│   └── train_aug/             # data train setelah augmentasi
├── model/
│   ├── cnn/cnn.keras
│   └── resnet50/resnet50.keras
├── notebooks/
│   ├── latih_cnn_colab.ipynb  # training CNN yang dipakai
│   ├── latih_resnet_colab.ipynb  # training ResNet50 yang dipakai
│   └── UAP_Semester7.ipynb    # percobaan awal
├── reports/                   # metrik, kurva, confusion matrix, Grad-CAM
├── src/
│   ├── app.py                 # pengaturan halaman dan navigasi
│   ├── pipeline/
│   │   ├── check_data.py
│   │   ├── prepare_data.py    # pembersihan dan split data
│   │   ├── augment.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── redraw_gradcam.py  # menggambar ulang Grad-CAM
│   │   ├── ringkas_data.py    # ringkasan jumlah data
│   │   └── isi_gap.py         # menghitung akurasi train dan validasi
│   ├── utils/
│   │   ├── config.py
│   │   ├── gradcam.py
│   │   ├── model_utils.py     # arsitektur model
│   │   └── ui.py              # komponen tampilan dan prediksi
│   └── views/
│       ├── home.py
│       ├── classify.py
│       ├── performance.py
│       ├── errors.py
│       ├── encyclopedia.py
│       └── dataset.py
├── .gitattributes
├── .gitignore
├── pdm.lock
├── pyproject.toml
├── requirements.txt
├── README.md
└── streamlit_app.py           # titik masuk aplikasi
```
