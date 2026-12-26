"""Langkah 2 - Augmentasi offline HANYA untuk data train (val/test tidak disentuh).

Jalankan:  pdm run augment
Hasil   :  data/train_aug/<kelas>/*.jpg  (train asli + hasil augmentasi, seimbang per kelas)

Total data train dinaikkan sampai C.AUG_TARGET_TOTAL (default 10.000).
"""
import math
import random
import shutil

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from src.utils import config as C


def augment_image(img, rng):
    """Satu kombinasi acak: flip, rotasi, crop-zoom, warna, blur ringan."""
    w, h = img.size
    if rng.random() < 0.5:
        img = ImageOps.mirror(img)
    img = img.rotate(rng.uniform(-25, 25), resample=Image.BILINEAR, fillcolor=(124, 116, 104))
    scale = rng.uniform(0.65, 1.0)
    ratio = rng.uniform(0.85, 1.15)
    cw = min(w, int(w * scale * ratio))
    ch = min(h, int(h * scale / ratio))
    left = rng.randint(0, w - cw)
    top = rng.randint(0, h - ch)
    img = img.crop((left, top, left + cw, top + ch)).resize((w, h), Image.BILINEAR)
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.7, 1.3))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.8, 1.2))
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.8, 1.2))
    if rng.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    return img


def main():
    train_root = C.SPLIT_DIR / "train"
    if not train_root.is_dir():
        raise SystemExit("data/split/train belum ada. Jalankan dulu: pdm run prepare")
    rng = random.Random(C.SEED)
    if C.TRAIN_AUG_DIR.exists():
        shutil.rmtree(C.TRAIN_AUG_DIR)

    per_class = math.ceil(C.AUG_TARGET_TOTAL / C.NUM_CLASSES)
    grand_total = 0
    print(f"Target total train: {C.AUG_TARGET_TOTAL}  ->  {per_class} gambar per kelas")
    for cls in C.CLASSES:
        originals = sorted((train_root / cls).glob("*.jpg"))
        out_dir = C.TRAIN_AUG_DIR / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        for p in originals:
            shutil.copy2(p, out_dir / p.name)
        need = max(0, per_class - len(originals))
        for i in range(need):
            with Image.open(rng.choice(originals)) as im:
                aug = augment_image(im.convert("RGB"), rng)
            aug.save(out_dir / f"{cls}_aug_{i:05d}.jpg", quality=92)
        n = len(originals) + need
        grand_total += n
        print(f"{cls:12s} asli={len(originals):4d}  augmentasi={need:5d}  total={n}")
    print(f"\nTotal data train setelah augmentasi: {grand_total}")
    print("Lanjut: pdm run train")


if __name__ == "__main__":
    main()
