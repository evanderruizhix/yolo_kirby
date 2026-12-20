import random
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

# Sesuaikan path ini jika dataset_final masih di root "Makalah 2"
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "data" / "dataset_final"
if not DATASET_DIR.exists():
    # Fallback jika skrip ditaruh langsung di Makalah 2/
    DATASET_DIR = Path(__file__).resolve().parent / "dataset_final"

OUT_IMG = BASE_DIR / "results" / "dataset_check_grid.jpg"
CLASS_NAMES = {0: "car", 1: "light_bulb", 2: "traffic_cone"}
CLASS_COLORS = {0: (255, 100, 100), 1: (100, 255, 100), 2: (100, 180, 255)}  # RGB
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

random.seed(42)


def check_split(split: str):
    img_dir = DATASET_DIR / split / "images"
    lbl_dir = DATASET_DIR / split / "labels"

    if not img_dir.exists() or not lbl_dir.exists():
        print(f"[ERROR] Folder untuk split '{split}' tidak ditemukan di {DATASET_DIR / split}")
        return []

    images = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
    labels = sorted([p for p in lbl_dir.iterdir() if p.suffix.lower() == ".txt"])

    img_stems = {p.stem: p for p in images}
    lbl_stems = {p.stem: p for p in labels}

    missing_lbl = set(img_stems.keys()) - set(lbl_stems.keys())
    missing_img = set(lbl_stems.keys()) - set(img_stems.keys())

    bad_format = 0
    bad_class = 0
    bad_range = 0
    empty_lbl = 0

    instance_counts = Counter()
    image_counts_per_class = defaultdict(set)
    valid_samples = []

    for stem, lbl_path in lbl_stems.items():
        if lbl_path.stat().st_size == 0:
            empty_lbl += 1
            continue

        lines_valid = []
        with open(lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                if len(parts) != 5:
                    bad_format += 1
                    continue

                cls_id = int(float(parts[0]))
                xc, yc, w, h = map(float, parts[1:])

                if cls_id not in CLASS_NAMES:
                    bad_class += 1
                    continue

                if not all(0.0 <= v <= 1.0 for v in (xc, yc, w, h)) or w <= 0 or h <= 0:
                    bad_range += 1
                    continue

                instance_counts[cls_id] += 1
                image_counts_per_class[cls_id].add(stem)
                lines_valid.append((cls_id, xc, yc, w, h))

        if stem in img_stems and lines_valid:
            valid_samples.append((img_stems[stem], lines_valid))

    print(f"\n=== SPLIT: {split.upper()} ===")
    print(f"Total Gambar : {len(images)} | Total Label : {len(labels)}")
    if missing_lbl:
        print(f"  [!] Gambar tanpa label : {len(missing_lbl)}")
    if missing_img:
        print(f"  [!] Label tanpa gambar : {len(missing_img)}")
    if empty_lbl:
        print(f"  [!] Label kosong (0KB) : {empty_lbl}")
    if bad_format:
        print(f"  [!] Baris bukan 5 angka (polygon/corrupt) : {bad_format}")
    if bad_class:
        print(f"  [!] Class ID tidak dikenal : {bad_class}")
    if bad_range:
        print(f"  [!] Koordinat di luar [0, 1] : {bad_range}")

    if not any([missing_lbl, missing_img, empty_lbl, bad_format, bad_class, bad_range]):
        print("  [OK] Semua file dan format label valid!")

    print("Distribusi per kelas:")
    for cid, cname in CLASS_NAMES.items():
        n_img = len(image_counts_per_class[cid])
        n_box = instance_counts[cid]
        print(f"  - {cid} ({cname:<12}): {n_img:>4} gambar | {n_box:>4} bounding box")

    return valid_samples


def draw_samples_grid(samples_by_split: dict, out_path: Path, n_per_split=4):
    rows = len(samples_by_split)
    cols = n_per_split
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    if rows == 1:
        axes = [axes]

    for r, (split, samples) in enumerate(samples_by_split.items()):
        chosen = random.sample(samples, min(n_per_split, len(samples)))
        for c in range(cols):
            ax = axes[r][c]
            ax.axis("off")
            if c >= len(chosen):
                continue

            img_path, boxes = chosen[c]
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h_img, w_img = img.shape[:2]

            for cls_id, xc, yc, w, h in boxes:
                x1 = int((xc - w / 2) * w_img)
                y1 = int((yc - h / 2) * h_img)
                x2 = int((xc + w / 2) * w_img)
                y2 = int((yc + h / 2) * h_img)
                color = CLASS_COLORS[cls_id]
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                cv2.putText(
                    img, CLASS_NAMES[cls_id], (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
                )

            ax.imshow(img)
            ax.set_title(f"{split}: {img_path.name[:22]}", fontsize=10)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\n[SAVED] Grid visualisasi tersimpan di: {out_path}")


def main():
    print(f"Memeriksa dataset di: {DATASET_DIR.resolve()}")
    samples_by_split = {}
    for split in ["train", "valid", "test"]:
        samples = check_split(split)
        if samples:
            samples_by_split[split] = samples

    if samples_by_split:
        draw_samples_grid(samples_by_split, OUT_IMG, n_per_split=4)


if __name__ == "__main__":
    main()