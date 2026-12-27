"""Buat gambar contoh dataset (1 foto per kelas) -> reports/contoh_dataset.png"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

from src.utils import config as C

fig, ax = plt.subplots(2, 5, figsize=(14, 6.2), layout="constrained")
for a, cls in zip(ax.ravel(), C.CLASSES):
    foto = sorted((C.SPLIT_DIR / "test" / cls).glob("*.jpg"))[0]
    with Image.open(foto) as im:
        a.imshow(ImageOps.fit(im.convert("RGB"), (300, 300)))
    a.set_title(f"{cls} ({C.ID_NAMES[cls]})", fontsize=11)
    a.axis("off")
fig.savefig(C.REPORT_DIR / "contoh_dataset.png", dpi=130)
print("Tersimpan: reports/contoh_dataset.png")
