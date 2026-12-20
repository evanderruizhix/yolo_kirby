from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
PREDS_DIR = RESULTS_DIR / "predictions"

# Dataset final (hasil build_dataset.py)
DATASET_DIR = DATA_DIR / "dataset_final"
DATA_YAML = DATASET_DIR / "data.yaml"
CLASS_NAMES = ["car", "light_bulb", "traffic_cone"]  # 0: car, 1: light_bulb, 2: traffic_cone

# Daftar model yang dibandingkan (nama_eksperimen: file_pretrained)
YOLO_MODELS = {
    "yolov8s": "yolov8s.pt",
    "yolo12s": "yolo12s.pt",
    "yolo26s": "yolo26s.pt",
}

# Hyperparameter training (dibuat sama untuk semua model)
TRAIN_CONFIG = {
    "epochs": 50,
    "imgsz": 640,
    "batch": 16,
    "seed": 42,
    "patience": 15,  # early stopping jika validasi tidak membaik
}

# Threshold evaluasi / inferensi default
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.7