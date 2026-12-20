"""Fine-tuning YOLO pretrained (COCO) pada dataset gabungan (car, light_bulb, traffic_cone).

Valid set hanya dipakai Ultralytics untuk memilih checkpoint terbaik (best.pt).
Contoh:
    uv run scripts/train_yolo.py --model yolov8s
    uv run scripts/train_yolo.py --model all
"""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultralytics import YOLO

from src import config


def parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


def train_one(model_key: str, args, extra: dict):
    pretrained_name = config.YOLO_MODELS[model_key]
    pretrained_path = config.MODELS_DIR / "pretrained" / pretrained_name
    weights = str(pretrained_path if pretrained_path.exists() else pretrained_name)

    print(f"\n=== Mulai Training: {model_key} ({weights}) ===")
    model = YOLO(weights)
    model.train(
        **{
            "data": str(args.data or config.DATA_YAML),
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "patience": args.patience,
            "device": args.device,
            "seed": config.TRAIN_CONFIG["seed"],
            "deterministic": True,
            "project": str(config.RESULTS_DIR / "yolo_runs"),
            "name": args.name or model_key,
            "exist_ok": True,
            "workers": args.workers,
            **extra,
        }
    )

    best = Path(model.trainer.best)
    if args.out != "none":
        out_path = Path(args.out) if args.out else config.MODELS_DIR / f"{model_key}_best.pt"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best, out_path)
        print(f"[OK] best.pt disalin ke {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        choices=list(config.YOLO_MODELS.keys()) + ["all"],
        default="yolov8s",
        help="model yang akan dilatih atau 'all' untuk ketiga model sekaligus",
    )
    ap.add_argument("--data", default=None, help="override path data.yaml")
    ap.add_argument("--epochs", type=int, default=config.TRAIN_CONFIG["epochs"])
    ap.add_argument("--imgsz", type=int, default=config.TRAIN_CONFIG["imgsz"])
    ap.add_argument("--batch", type=int, default=config.TRAIN_CONFIG["batch"])
    ap.add_argument("--patience", type=int, default=config.TRAIN_CONFIG["patience"])
    ap.add_argument("--device", default=None, help="mis. 0 atau cpu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default=None, help="nama folder run (hanya jika 1 model)")
    ap.add_argument("--out", default=None, help="tujuan salinan best.pt; 'none' = tidak disalin")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="argumen train Ultralytics lain")
    args = ap.parse_args()

    extra = {k: parse_value(v) for k, v in (s.split("=", 1) for s in args.set)}
    models_to_run = list(config.YOLO_MODELS.keys()) if args.model == "all" else [args.model]

    for m in models_to_run:
        train_one(m, args, extra)


if __name__ == "__main__":
    main()