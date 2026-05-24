"""Prepare dataset from local zips, train YOLOv8, and export backend/best.pt."""

from pathlib import Path
from ultralytics import YOLO

import os
import shutil
import tempfile
import zipfile

import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
ZIP_DIR = os.path.join(PROJECT_ROOT, "dataset")
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")
TRAINING_RUNS_DIR = os.path.join(BASE_DIR, "training_runs")
YOLOV8_MODEL = "yolov8n.pt"


def get_dataset_workdir():
    """Use a short path on Windows so long YOLO image names can extract."""
    custom = os.environ.get("AERIAL_DATA_DIR")
    if custom:
        return os.path.abspath(os.path.expanduser(custom))

    if os.name == "nt":
        short_root = os.path.join(
            os.environ.get("LOCALAPPDATA", tempfile.gettempdir()),
            "AerialDefenseSystem",
            "dataset",
        )
        return short_root

    return os.path.join(PROJECT_ROOT, "dataset")


DATASET_DIR = get_dataset_workdir()
COMBINED_DIR = os.path.join(DATASET_DIR, "combined_dataset")
DATA_YAML = os.path.join(DATASET_DIR, "data.yaml")

SOURCE_FOLDERS = ("human_data", "drone_data", "quad_data")
ZIP_KEYWORDS = (
    ("human", "human_data"),
    ("drone", "drone_data"),
    ("quad", "quad_data"),
)
SPLITS = ("train", "valid", "test")


def _has_split_images(folder):
    train_images = os.path.join(folder, "train", "images")
    return os.path.isdir(train_images) and bool(os.listdir(train_images))


def find_dataset_zip(keyword):
    if not os.path.isdir(ZIP_DIR):
        return None
    for name in os.listdir(ZIP_DIR):
        lower = name.lower()
        if keyword in lower and lower.endswith(".zip"):
            return os.path.join(ZIP_DIR, name)
    return None


def _open_target(path):
    abs_path = os.path.abspath(path)
    if os.name == "nt" and len(abs_path) >= 240 and not abs_path.startswith("\\\\?\\"):
        return "\\\\?\\" + abs_path
    return abs_path


def safe_copy2(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(_open_target(src), "rb") as handle_src, open(_open_target(dst), "wb") as handle_dst:
        shutil.copyfileobj(handle_src, handle_dst)


def safe_extractall(archive, dest):
    os.makedirs(dest, exist_ok=True)
    for member in archive.infolist():
        relative = member.filename.replace("/", os.sep).replace("\\", os.sep)
        target = os.path.join(dest, relative)
        if member.is_dir() or relative.endswith(os.sep):
            os.makedirs(target, exist_ok=True)
            continue
        parent = os.path.dirname(target)
        os.makedirs(parent, exist_ok=True)
        with archive.open(member) as src, open(_open_target(target), "wb") as dst:
            shutil.copyfileobj(src, dst)


def extract_source_zips():
    for keyword, folder_name in ZIP_KEYWORDS:
        dest = os.path.join(DATASET_DIR, folder_name)
        if _has_split_images(dest):
            continue

        zip_path = find_dataset_zip(keyword)
        if not zip_path:
            raise FileNotFoundError(
                f"Missing dataset zip for '{keyword}' in {ZIP_DIR}. "
                f"Expected a file like dataset_{keyword}.zip"
            )

        print(f"Extracting {os.path.basename(zip_path)} -> {folder_name}/")
        os.makedirs(dest, exist_ok=True)
        with zipfile.ZipFile(zip_path) as archive:
            safe_extractall(archive, dest)


def merge_datasets():
    combined = Path(COMBINED_DIR)
    for split in SPLITS:
        (combined / split / "images").mkdir(parents=True, exist_ok=True)
        (combined / split / "labels").mkdir(parents=True, exist_ok=True)

    for folder_name in SOURCE_FOLDERS:
        source_root = Path(DATASET_DIR) / folder_name
        if not source_root.is_dir():
            raise FileNotFoundError(
                f"Source folder not found: {source_root}. "
                "Run extract_source_zips() or add dataset zips."
            )

        for split in SPLITS:
            for kind in ("images", "labels"):
                src = source_root / split / kind
                if not src.is_dir():
                    continue
                for file_path in src.iterdir():
                    if file_path.is_file():
                        dest = combined / split / kind / file_path.name
                        safe_copy2(str(file_path), str(dest))

    train_images = combined / "train" / "images"
    if not train_images.is_dir() or not any(train_images.iterdir()):
        raise RuntimeError(
            f"Merged dataset is empty at {COMBINED_DIR}. "
            "Check dataset zip contents."
        )
    print(f"Merged dataset ready at {COMBINED_DIR}")


def resolve_yolov8_weights():
    """Use local YOLOv8n weights if present, else let Ultralytics download."""
    for path in (
        os.path.join(PROJECT_ROOT, YOLOV8_MODEL),
        os.path.join(BASE_DIR, YOLOV8_MODEL),
    ):
        if os.path.isfile(path):
            return os.path.abspath(path)
    return YOLOV8_MODEL


def _polygon_to_bbox(values):
    xs = values[0::2]
    ys = values[1::2]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    return (
        (x_min + x_max) / 2,
        (y_min + y_max) / 2,
        x_max - x_min,
        y_max - y_min,
    )


def _normalize_label_line(parts):
    if len(parts) < 5:
        return None
    cls_id = parts[0]
    try:
        values = [float(v) for v in parts[1:]]
    except ValueError:
        return None

    if len(values) == 4:
        return f"{cls_id} {values[0]:.6g} {values[1]:.6g} {values[2]:.6g} {values[3]:.6g}"

    if len(values) >= 6 and len(values) % 2 == 0:
        xc, yc, w, h = _polygon_to_bbox(values)
        return f"{cls_id} {xc:.6g} {yc:.6g} {w:.6g} {h:.6g}"

    return None


def normalize_detection_labels():
    """Convert mixed segment/box labels to YOLOv8 detection-only format."""
    combined = Path(COMBINED_DIR)
    if not combined.is_dir():
        return

    files_updated = 0
    segments_converted = 0

    for split in SPLITS:
        labels_dir = combined / split / "labels"
        if not labels_dir.is_dir():
            continue

        for label_file in labels_dir.glob("*.txt"):
            output_lines = []
            changed = False

            for raw_line in label_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) > 5:
                    changed = True
                    segments_converted += 1
                normalized = _normalize_label_line(parts)
                if normalized:
                    output_lines.append(normalized)

            new_content = "\n".join(output_lines)
            if output_lines:
                new_content += "\n"
            label_file.write_text(new_content, encoding="utf-8")
            if changed:
                files_updated += 1

    for cache_file in combined.rglob("*.cache"):
        cache_file.unlink(missing_ok=True)

    print(
        f"YOLOv8 detect labels ready "
        f"({files_updated} files had segments converted, "
        f"{segments_converted} segment lines total)"
    )


def write_data_yaml():
    path_value = Path(COMBINED_DIR).as_posix()
    content = f"""path: {path_value}
train: train/images
val: valid/images
test: test/images

names:
  0: Soldier
  1: Civilian
  2: Drone
  3: Quadcopter
"""
    with open(DATA_YAML, "w", encoding="utf-8") as handle:
        handle.write(content.strip() + "\n")
    return DATA_YAML


def find_latest_train_weights():
    if not os.path.isdir(TRAINING_RUNS_DIR):
        raise FileNotFoundError("Training output folder not found.")

    candidates = []
    for root, _dirs, files in os.walk(TRAINING_RUNS_DIR):
        if os.path.basename(root) == "weights" and "best.pt" in files:
            candidates.append(os.path.join(root, "best.pt"))

    if not candidates:
        raise FileNotFoundError("Training finished but best.pt was not created.")

    return max(candidates, key=os.path.getmtime)


def cuda_install_help():
    return (
        "GPU training requires CUDA-enabled PyTorch.\n"
        f"  torch {torch.__version__}, cuda build: {torch.version.cuda}\n"
        f"  torch.cuda.is_available() = {torch.cuda.is_available()}\n\n"
        "Python 3.14 only ships CPU wheels. Use Python 3.12 in a venv:\n"
        "  powershell -ExecutionPolicy Bypass -File backend/setup_gpu.ps1\n"
        "  backend\\venv\\Scripts\\python backend\\app.py\n\n"
        "Or manually:\n"
        "  py -3.12 -m venv backend\\venv\n"
        "  backend\\venv\\Scripts\\pip install torch torchvision "
        "--index-url https://download.pytorch.org/whl/cu124\n"
        "  backend\\venv\\Scripts\\pip install -r backend\\requirements.txt"
    )


def resolve_training_device():
    """Default to GPU 0. Set AERIAL_ALLOW_CPU=1 only to permit CPU fallback."""
    requested = os.environ.get("AERIAL_DEVICE", "0").strip().lower()
    allow_cpu = os.environ.get("AERIAL_ALLOW_CPU", "").strip() == "1"

    if requested == "cpu":
        if allow_cpu:
            print("Training on CPU (AERIAL_ALLOW_CPU=1)")
            return "cpu"
        raise RuntimeError(
            "CPU training disabled. Use GPU (default) or set AERIAL_ALLOW_CPU=1."
        )

    if torch.cuda.is_available():
        gpu_id = int(requested) if requested.isdigit() else 0
        if gpu_id >= torch.cuda.device_count():
            raise RuntimeError(
                f"GPU {gpu_id} not found. "
                f"Available GPUs: {torch.cuda.device_count()}"
            )
        name = torch.cuda.get_device_name(gpu_id)
        print(f"Training on GPU {gpu_id}: {name}")
        return gpu_id

    if allow_cpu:
        print("WARNING: CUDA not available — falling back to CPU.")
        return "cpu"

    raise RuntimeError(cuda_install_help())


def train_and_export():
    device = resolve_training_device()
    if device == "cpu":
        batch = int(os.environ.get("AERIAL_TRAIN_BATCH", "4"))
        epochs = int(os.environ.get("AERIAL_TRAIN_EPOCHS", "50"))
    else:
        # RTX 3050 4GB — smaller batch avoids paging-file / CUDA OOM errors
        batch = int(os.environ.get("AERIAL_TRAIN_BATCH", "8"))
        epochs = int(os.environ.get("AERIAL_TRAIN_EPOCHS", "50"))

    workers = 0 if os.name == "nt" else int(os.environ.get("AERIAL_TRAIN_WORKERS", "4"))
    weights = resolve_yolov8_weights()

    print(f"YOLOv8 training: model={weights}, device={device}, epochs={epochs}, batch={batch}")
    print(f"workers={workers} (0 on Windows prevents multiprocessing errors)")

    yolo = YOLO(weights)
    yolo.train(
        data=write_data_yaml(),
        task="detect",
        epochs=epochs,
        imgsz=640,
        batch=batch,
        device=device,
        workers=workers,
        cache=False,
        augment=True,
        patience=10,
        project=TRAINING_RUNS_DIR,
        name="train",
        exist_ok=True,
    )

    weights = find_latest_train_weights()
    shutil.copy2(weights, MODEL_PATH)
    print(f"Saved trained weights to {MODEL_PATH}")
    return MODEL_PATH


def prepare_dataset():
    os.makedirs(ZIP_DIR, exist_ok=True)
    os.makedirs(DATASET_DIR, exist_ok=True)
    if _has_split_images(COMBINED_DIR):
        print(f"Using existing merged dataset at {COMBINED_DIR}")
    else:
        extract_source_zips()
        merge_datasets()
    normalize_detection_labels()


def build_and_train():
    if os.path.isfile(MODEL_PATH):
        return MODEL_PATH

    print("=" * 60)
    print("best.pt not found — building dataset and training locally")
    print("=" * 60)
    prepare_dataset()
    return train_and_export()


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    build_and_train()
