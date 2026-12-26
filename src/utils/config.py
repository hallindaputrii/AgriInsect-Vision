"""Konfigurasi terpusat proyek UAP. Semua skrip membaca nilai dari sini."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # folder utama proyek

# ---------------------------------------------------------------- folder
# Letakkan hasil ekstrak Animal.zip di data/raw/Animal (atau set UAP_RAW_DIR).
RAW_DIR = Path(os.getenv("UAP_RAW_DIR", ROOT / "data" / "raw" / "Animal"))
SPLIT_DIR = ROOT / "data" / "split"          # train / val / test (data asli)
TRAIN_AUG_DIR = ROOT / "data" / "train_aug"  # train asli + hasil augmentasi
MODEL_DIR = ROOT / "model"
REPORT_DIR = ROOT / "reports"

# ---------------------------------------------------------------- kelas
# Nama folder di dataset (urut abjad, sama dengan urutan label Keras).
CLASSES = sorted([
    "bee", "butterfly", "ladybugs", "dragonfly", "mantis",
    "beetle", "caterpillar", "grasshopper", "moth", "fly",
])
NUM_CLASSES = len(CLASSES)

# Nama tampilan (Indonesia) dan peran ekologis di lahan pertanian.
ID_NAMES = {
    "bee": "Lebah", "butterfly": "Kupu-kupu", "ladybugs": "Kumbang koksi",
    "dragonfly": "Capung", "mantis": "Belalang sembah", "beetle": "Kumbang",
    "caterpillar": "Ulat", "grasshopper": "Belalang", "moth": "Ngengat",
    "fly": "Lalat",
}
ROLES = {
    "bee": "Penyerbuk", "butterfly": "Penyerbuk",
    "ladybugs": "Predator hama", "dragonfly": "Predator hama",
    "mantis": "Predator hama",
    "beetle": "Hama", "caterpillar": "Hama", "grasshopper": "Hama",
    "moth": "Hama", "fly": "Hama",
}

# ---------------------------------------------------------------- data
_size = int(os.getenv("UAP_IMG_SIZE", 224))
IMG_SIZE = (_size, _size)
BATCH_SIZE = int(os.getenv("UAP_BATCH", 32))
SEED = 42
BALANCE = os.getenv("UAP_BALANCE", "1") == "1"   # samakan jumlah tiap kelas (undersampling)
SPLIT_RATIO = (0.70, 0.15, 0.15)             # train / val / test
MIN_TOTAL_IMAGES = 3000                      # syarat UAP: minimal 3.000 foto
AUG_TARGET_TOTAL = int(os.getenv("UAP_AUG_TARGET", 10000))  # jumlah data train setelah augmentasi

# ---------------------------------------------------------------- training
PRETRAINED = None if os.getenv("UAP_NO_PRETRAINED") == "1" else "imagenet"
EPOCHS_CNN = int(os.getenv("UAP_EPOCHS_CNN", 80))
EPOCHS_HEAD = int(os.getenv("UAP_EPOCHS_HEAD", 12))          # ResNet50 fase 1 (backbone beku)
EPOCHS_FINETUNE = int(os.getenv("UAP_EPOCHS_FINETUNE", 12))  # ResNet50 fase 2 (fine-tuning)
FINE_TUNE_LAYERS = 30

MODEL_LABELS = {"cnn": "CNN Baseline", "resnet50": "ResNet50"}


def model_path(kind):
    """Lokasi file model: model/<kind>/<kind>.keras"""
    return MODEL_DIR / kind / f"{kind}.keras"
