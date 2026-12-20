from pathlib import Path
import cv2
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Direktori sumber & tujuan
BASE_DIR = Path("results/predictions/yolo12s")
BENAR_DIR = BASE_DIR / "contoh_benar"
SALAH_DIR = BASE_DIR / "contoh_salah"
OUT_DIR = Path("results/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Hardcode file yang dipilih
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


def make_grid_2x2_centered(items, out_path: Path):
    fig = plt.figure(figsize=(8.0, 5.4))
    gs = GridSpec(2, 4, figure=fig, wspace=0.12, hspace=0.22)

    positions = [
        gs[0, 0:2],  # Baris 1, kiri
        gs[0, 2:4],  # Baris 1, kanan
        gs[1, 1:3],  # Baris 2, tengah
    ]

    for pos, (label, img_path) in zip(positions, items):
        ax = fig.add_subplot(pos)
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Gambar tidak ditemukan: {img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        ax.imshow(img_rgb)
        ax.set_title(label, fontsize=11, y=-0.15)
        ax.axis("off")

    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    make_grid_2x2_centered(CONTOH_BENAR, OUT_DIR / "fig4_contoh_benar.png")
    make_grid_2x2_centered(CONTOH_SALAH, OUT_DIR / "fig5_contoh_salah.png")