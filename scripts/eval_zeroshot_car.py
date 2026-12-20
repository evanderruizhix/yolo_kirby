"""Evaluasi zero-shot YOLO pretrained COCO khusus kelas 'car' pada test set Kirby.

Contoh:
    uv run scripts/eval_zeroshot_car.py --model yolov8s
    uv run scripts/eval_zeroshot_car.py --model all
"""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from ultralytics import YOLO

from src import config
from src.dataset import load_split, read_image, yolo_to_xyxy
from src.visualization import draw_box

COCO_CAR_ID = 2  # ID kelas 'car' pada dataset COCO standar
OUR_CAR_ID = 0   # ID kelas 'car' pada dataset_final / kirby_test


def box_iou(box1, box2) -> float:
    x1, y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    x2, y2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter == 0:
        return 0.0
    a1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    a2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    return inter / (a1 + a2 - inter + 1e-9)


def eval_zeroshot(model_key: str, car_samples, conf: float, iou_match: float, device):
    pretrained_name = config.YOLO_MODELS[model_key]
    model = YOLO(pretrained_name)

    tp, fp, fn = 0, 0, 0
    times = []
    out_dir = config.PREDS_DIR / f"{model_key}_zeroshot_car"
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, s in enumerate(car_samples):
        img = read_image(s.image_path)
        h, w = img.shape[:2]
        gt_boxes = [yolo_to_xyxy(b.bbox, w, h) for b in s.boxes if b.class_id == OUR_CAR_ID]

        t0 = time.perf_counter()
        res = model.predict(
            img,
            classes=[COCO_CAR_ID],  # hanya deteksi 'car' dari COCO
            conf=conf,
            imgsz=config.TRAIN_CONFIG["imgsz"],
            device=device,
            verbose=False,
        )[0]
        times.append((time.perf_counter() - t0) * 1000)

        pred_boxes = res.boxes.xyxy.cpu().numpy().tolist()
        pred_confs = res.boxes.conf.cpu().numpy().tolist()

        matched_gt = set()
        for pb in pred_boxes:
            best_iou, best_j = 0.0, -1
            for j, gb in enumerate(gt_boxes):
                if j in matched_gt:
                    continue
                v = box_iou(pb, gb)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_iou >= iou_match and best_j != -1:
                tp += 1
                matched_gt.add(best_j)
            else:
                fp += 1
        fn += len(gt_boxes) - len(matched_gt)

        # Simpan maksimal 10 contoh visual
        if idx < 10:
            vis = img.copy()
            for gb in gt_boxes:
                vis = draw_box(vis, gb, "GT: car", (200, 120, 0), label_below=True)
            for pb, pc in zip(pred_boxes, pred_confs):
                vis = draw_box(vis, pb, f"pred car {pc:.2f}", (0, 170, 0))
            cv2.imwrite(str(out_dir / s.image_path.name), vis)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    summary = {
        "model": f"{model_key}_zeroshot",
        "n_car_images": len(car_samples),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "waktu_ms_mean": float(np.mean(times)),
    }
    print(f"\n== Zero-Shot CAR: {model_key} ==")
    for k, v in summary.items():
        if k == "model":
            continue
        print(f"{k:15s}: {v:.4f}" if isinstance(v, float) else f"{k:15s}: {v}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(config.YOLO_MODELS.keys()) + ["all"], default="all")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou-match", type=float, default=0.5)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    all_test = load_split(config.DATASET_DIR, "test")
    # Filter hanya gambar Kirby yang punya ground truth 'car' (class_id == 0)
    car_samples = [s for s in all_test if any(b.class_id == OUR_CAR_ID for b in s.boxes)]
    print(f"Total gambar test Kirby khusus kelas 'car': {len(car_samples)}")

    models_to_run = list(config.YOLO_MODELS.keys()) if args.model == "all" else [args.model]
    summaries = [eval_zeroshot(m, car_samples, args.conf, args.iou_match, args.device) for m in models_to_run]

    if summaries:
        config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
        out_csv = config.METRICS_DIR / "zeroshot_car_comparison.csv"
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
            wr.writeheader()
            wr.writerows(summaries)
        print(f"\n[SAVED] Hasil zero-shot tersimpan di: {out_csv}")


if __name__ == "__main__":
    main()