"""Evaluasi akhir pada test set Kirby: mAP50, mAP50-95, Precision, Recall, accuracy top-1, macro F1, confusion matrix, waktu.

Contoh:
    uv run scripts/evaluate.py --model yolov8s
    uv run scripts/evaluate.py --model all
"""

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from src import config
from src.dataset import load_split, read_image, yolo_to_xyxy
from src.detector import YoloRecognizer
from src.metrics import NO_PRED, evaluate
from src.visualization import draw_box, plot_confusion_matrix


def select_yolo_conf(rec: YoloRecognizer, valid_samples, n_classes: int):
    """Memilih conf threshold di valid set yang memaksimalkan accuracy top-1."""
    dets = [rec.detect(read_image(s.image_path), conf=0.001) for s in valid_samples]
    y = [s.boxes[0].class_id for s in valid_samples if s.boxes]
    dets = [ds for s, ds in zip(valid_samples, dets) if s.boxes]

    best = None
    for conf in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
        pred = [next((d.class_id for d in ds if d.conf >= conf), NO_PRED) for ds in dets]
        acc = evaluate(y, pred, n_classes)["accuracy"]
        if best is None or acc > best[1]:
            best = (conf, acc)
    return best


def save_examples(samples, rows, classes, out_dir: Path, n: int = 6):
    for kind, cond in [
        ("benar", lambda s, r: s.boxes and r["pred"] == s.boxes[0].class_id),
        ("salah", lambda s, r: s.boxes and r["pred"] != s.boxes[0].class_id),
    ]:
        d = out_dir / f"contoh_{kind}"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)

        picked = [(s, r) for s, r in zip(samples, rows) if cond(s, r)]
        if kind == "benar":
            picked = picked[:n]

        for s, r in picked:
            img = read_image(s.image_path)
            h, w = img.shape[:2]
            for b in s.boxes:
                img = draw_box(
                    img,
                    yolo_to_xyxy(b.bbox, w, h),
                    f"GT: {classes[b.class_id]}",
                    (200, 120, 0),
                    label_below=True,
                )
            if r["box"] is not None:
                lbl = classes[r["pred"]] if r["pred"] != NO_PRED else "?"
                color = (0, 170, 0) if kind == "benar" else (0, 0, 220)
                img = draw_box(img, r["box"], f"{lbl} {r['conf']:.2f}", color)
            cv2.imwrite(str(d / s.image_path.name), img)


def eval_one(model_key: str, test_samples, valid_samples, classes, device):
    weights = config.MODELS_DIR / f"{model_key}_best.pt"
    if not weights.exists():
        print(f"[SKIP] Bobot tidak ditemukan: {weights}")
        return None

    rec = YoloRecognizer(weights, device=device, imgsz=config.TRAIN_CONFIG["imgsz"])
    rec.conf, _ = select_yolo_conf(rec, valid_samples, len(classes))
    rec.warmup()

    rows = []
    for s in test_samples:
        img = read_image(s.image_path)
        t0 = time.perf_counter()
        dets = rec.detect(img)
        dt = time.perf_counter() - t0
        top = dets[0] if dets else None
        rows.append(
            dict(
                pred=top.class_id if top else NO_PRED,
                conf=top.conf if top else 0.0,
                box=top.box if top else None,
                time=dt,
            )
        )

    # mAP standar Ultralytics pada test set (Kirby)
    m = rec.model.val(
        data=str(config.DATA_YAML),
        split="test",
        imgsz=rec.imgsz,
        device=device,
        plots=False,
        verbose=False,
        project=str(config.RESULTS_DIR / "yolo_runs"),
        name=f"{model_key}_test",
        exist_ok=True,
    )

    y_true = [s.boxes[0].class_id for s in test_samples if s.boxes]
    y_pred = [r["pred"] for s, r in zip(test_samples, rows) if s.boxes]
    res = evaluate(y_true, y_pred, len(classes))
    times = np.array([r["time"] for r in rows]) * 1000

    out_dir = config.PREDS_DIR / model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "model": model_key,
        "n_test": len(test_samples),
        "mAP50": float(m.box.map50),
        "mAP50-95": float(m.box.map),
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
        "accuracy_top1": res["accuracy"],
        "macro_f1": res["macro_f1"],
        "n_tidak_terdeteksi": res["n_no_pred"],
        "conf_threshold": rec.conf,
        "iou_threshold": rec.iou,
        "waktu_ms_mean": float(times.mean()),
        "waktu_ms_median": float(np.median(times)),
    }

    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_confusion_matrix(
        res["confusion_matrix"],
        classes,
        f"{model_key} - Kirby Test Set",
        out_dir / "confusion_matrix.png",
    )
    with open(out_dir / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["filename", "gt", "pred", "conf", "time_ms"])
        for s, r in zip(test_samples, rows):
            gt = classes[s.boxes[0].class_id] if s.boxes else "kosong"
            pred = classes[r["pred"]] if r["pred"] != NO_PRED else "tidak_terdeteksi"
            wr.writerow([s.image_path.name, gt, pred, f"{r['conf']:.4f}", f"{r['time'] * 1000:.1f}"])
    save_examples(test_samples, rows, classes, out_dir)

    print(f"\n== {model_key} ==")
    for k, v in summary.items():
        if k == "model":
            continue
        print(f"{k:20s}: {v:.4f}" if isinstance(v, float) else f"{k:20s}: {v}")
    print("confusion matrix (kolom terakhir = tidak terdeteksi):")
    print(res["confusion_matrix"])
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        choices=list(config.YOLO_MODELS.keys()) + ["all"],
        default="all",
    )
    ap.add_argument("--device", default=None, help="mis. 0 atau cpu")
    args = ap.parse_args()

    classes = config.CLASS_NAMES
    test_samples = load_split(config.DATASET_DIR, "test")
    valid_samples = load_split(config.DATASET_DIR, "valid")
    models_to_run = list(config.YOLO_MODELS.keys()) if args.model == "all" else [args.model]

    summaries = []
    for m in models_to_run:
        s = eval_one(m, test_samples, valid_samples, classes, args.device)
        if s:
            summaries.append(s)

    if summaries:
        config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
        csv_path = config.METRICS_DIR / "comparison.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
            wr.writeheader()
            wr.writerows(summaries)
        print(f"\n[SAVED] Ringkasan perbandingan tersimpan di: {csv_path}")


if __name__ == "__main__":
    main()