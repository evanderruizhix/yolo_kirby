# Evaluating Cross-Domain Object Detection Generalization of YOLO Models on Kirby Mouthful Mode Transformations

This repository contains the dataset, fine-tuned model weights, experiment scripts, and evaluation results for the research paper titled *"Evaluating Cross-Domain Object Detection Generalization of YOLO Models on Kirby Mouthful Mode Transformations"* (IF4073 Digital Image Processing, Institut Teknologi Bandung).

This study evaluates the cross-domain object detection generalization of three small-scale YOLO variants (**YOLOv8s**, **YOLO12s**, and **YOLO26s**) trained on real-world photographs and tested on stylized *Kirby Mouthful Mode* transformations across three object classes: `car`, `light_bulb`, and `traffic_cone`.

## Repository Structure

```text
├── data/                        # Source-domain (real-world) & target-domain (Kirby Mouthful Mode) datasets
├── models/                      # Best fine-tuned model weight checkpoints
│   ├── yolov8s_best.pt
│   ├── yolo12s_best.pt
│   └── yolo26s_best.pt
├── results/
│   ├── figures/                 # Figures and confusion matrices used in the paper
│   ├── metrics/
│   │   ├── comparison.csv
│   │   └── zeroshot_car_comparison.csv
│   ├── predictions/             # Qualitative prediction outputs on the test set
│   └── yolo_runs/               # Full YOLO training and validation logs/outputs
├── scripts/
│   ├── train_yolo.py            # Fine-tuning script for YOLOv8s, YOLO12s, and YOLO26s
│   ├── evaluate.py              # Evaluation script for fine-tuned models on the test set
│   ├── eval_zeroshot_car.py     # Zero-shot evaluation script (pretrained COCO) on the car class
│   └── make_qualitative_figs.py # Script to generate qualitative figures (correct & failure cases)
├── src/                         # Supporting modules
│   ├── config.py                # Path and hyperparameter configuration
│   ├── dataset.py               # Dataset management utilities
│   ├── detector.py              # YOLO inference and detector wrapper
│   ├── metrics.py               # Evaluation metric computations (mAP, F1, etc.)
│   └── visualization.py         # Visualization utilities for results and confusion matrices
├── pyproject.toml               # Project configuration and dependencies
└── uv.lock                      # Dependency lockfile (uv)
```

## Prerequisites & Setup

This project uses [`uv`](https://docs.astral.sh/uv/) for dependency management.

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install dependencies**
   ```bash
   uv sync
   ```
   *(Alternatively, if using `pip`, activate a Python ≥ 3.14 virtual environment and install the dependencies listed in `pyproject.toml`.)*

3. **Hardware Note**
   Training and GPU-accelerated evaluation were executed on an NVIDIA Tesla T4 GPU (15 GB VRAM, CUDA 13.0) with PyTorch 2.14 and Ultralytics ≥ 8.4.231. Running inference on CPU is also supported, though latency measurements will differ.

## How to Run

Run the scripts in the following order using `uv run` from the project root directory (adjust flags if your script uses CLI arguments; default paths and hyperparameters are defined in `src/config.py`):

### 1. Train (Fine-Tune) YOLO Models
Fine-tunes `yolov8s.pt`, `yolo12s.pt`, and `yolo26s.pt` on the source-domain dataset (`data/`). Outputs and best checkpoints are saved under `results/yolo_runs/` and `models/`.
```bash
uv run python scripts/train_yolo.py
```

### 2. Evaluate Fine-Tuned Models
Evaluates the fine-tuned models on the 300 *Kirby Mouthful Mode* test images, computes metrics (mAP50, mAP50-95, Precision, Recall, Top-1 Accuracy, Macro F1-Score, latency), and saves outputs to `results/metrics/comparison.csv` and `results/figures/`.
```bash
uv run python scripts/evaluate.py
```

### 3. Run Zero-Shot Baseline Evaluation (`car` Class)
Evaluates the original COCO-pretrained models directly on the 100 `car` test images without fine-tuning, saving results to `results/metrics/zeroshot_car_comparison.csv`.
```bash
uv run python scripts/eval_zeroshot_car.py
```

### 4. Generate Qualitative Figures
Produces the visual comparison grids for representative correct detections and failure cases from the prediction outputs.
```bash
uv run python scripts/make_qualitative_figs.py
```

## Dataset & Experimental Configuration

- **Source Domain (Train & Valid):** Real-world photographs compiled from three public datasets on Roboflow Universe (`car`, `light_bulb`, and `traffic_cone`), each contributing 480 training and 120 validation images (1,440 training and 360 validation images total).
- **Target Domain (Test):** Gameplay screenshots from *Kirby and the Forgotten Land* extracted from a full walkthrough video on YouTube and manually annotated in Roboflow using the YOLO format (100 images per class, 300 test images total).
- **Hyperparameters:** `imgsz=640`, `epochs=50`, `batch=16`, `patience=15`, `seed=42`, NMS IoU threshold `0.7`.

## Key Results Summary

### Fine-Tuned Multi-Class Evaluation (300 Test Images)

| Metric | YOLOv8s | YOLO12s | YOLO26s |
| :--- | :---: | :---: | :---: |
| mAP50 | 0.1583 | **0.2305** | 0.1578 |
| mAP50-95 | 0.0911 | **0.1373** | 0.0893 |
| Precision | **0.3907** | 0.3693 | 0.3766 |
| Recall | 0.1700 | **0.2858** | 0.1724 |
| Top-1 Accuracy | 0.1967 | **0.2467** | 0.1967 |
| Macro F1-Score | 0.2795 | 0.2794 | **0.2830** |
| Undetected Instances | 178 | **103** | 180 |
| Mean Latency (ms/image) | **12.16** | 17.38 | 14.64 |

### Zero-Shot Evaluation on the `car` Class (100 Test Images)

| Metric | YOLOv8s | YOLO12s | YOLO26s |
| :--- | :---: | :---: | :---: |
| Precision | 0.6857 | 0.7143 | **0.8158** |
| Recall | 0.2400 | 0.2000 | **0.3100** |
| F1-Score | 0.3556 | 0.3125 | **0.4493** |
| Mean Latency (ms/image) | 21.18 | 19.50 | **15.69** |

## Author

**Ahmad Evander Ruizhi Xavier** (18223064)  
Informatics Study Program  
School of Electrical Engineering and Informatics, Institut Teknologi Bandung