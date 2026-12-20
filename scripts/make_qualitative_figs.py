from pathlib import Path
import cv2
import matplotlib.pyplot as plt

# Direktori sumber & tujuan
BASE_DIR = Path("results/predictions/yolo12s")
BENAR_DIR = BASE_DIR / "contoh_benar"
SALAH_DIR = BASE_DIR / "contoh_salah"
OUT_DIR = Path("results/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Hardcode file yang dipilih (silakan ganti nama file sesuai keinginan)
CONTOH_BENAR = [
    ("(a) car", BENAR_DIR / "car_5_kirby_0040.jpg"),
    ("(b) light_bulb", BENAR_DIR / "light_bulb_5_kirby_0214.jpg"),
    ("(c) traffic_cone", BENAR_DIR / "traffic_cone_5_kirby_0105.jpg"),
]

CONTOH_SALAH = [
    ("(a) car", SALAH_DIR / "kirby_0074.jpg"),
    ("(b) light_bulb", SALAH_DIR / "kirby_0240.jpg"),
    ("(c) traffic_cone", SALAH_DIR / "kirby_0123.jpg"),
]


def make_strip(items, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.3))

    for ax, (label, img_path) in zip(axes, items):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Gambar tidak ditemukan: {img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        ax.imshow(img_rgb)
        ax.set_title(label, fontsize=10, y=-0.16)
        ax.axis("off")

    plt.tight_layout(w_pad=0.6)
    plt.subplots_adjust(bottom=0.14)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    make_strip(CONTOH_BENAR, OUT_DIR / "fig4_contoh_benar.png")
    make_strip(CONTOH_SALAH, OUT_DIR / "fig5_contoh_salah.png")