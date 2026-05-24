from flask import Flask, jsonify, request, send_file
from werkzeug.utils import secure_filename

import mimetypes
import os
import shutil
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "best.pt")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
INPUT_DIR = os.path.join(OUTPUT_DIR, "input")
RUNS_DIR = os.path.join(OUTPUT_DIR, "runs")

ALLOWED_EXTENSIONS = {
    "mp4", "avi", "mov", "mkv", "webm",
    "jpg", "jpeg", "png", "bmp", "gif", "webp",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MEDIA_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS

app = Flask(__name__)
model = None


@app.after_request
def expose_headers(response):
    response.headers["Access-Control-Expose-Headers"] = (
        "X-Media-Kind, Content-Type, Content-Disposition"
    )
    return response


def inference_device():
    import torch
    return 0 if torch.cuda.is_available() else "cpu"


def resolve_model_path():
    """Return path to trained weights if found, else the default expected path."""
    env_path = os.environ.get("AERIAL_MODEL_PATH")
    if env_path:
        env_path = os.path.abspath(os.path.expanduser(env_path))
        if os.path.isfile(env_path):
            return env_path

    candidates = [
        DEFAULT_MODEL_PATH,
        os.path.join(PROJECT_ROOT, "best.pt"),
    ]

    runs_roots = [
        os.path.join(BASE_DIR, "runs"),
        os.path.join(BASE_DIR, "outputs", "runs"),
        os.path.join(PROJECT_ROOT, "runs"),
    ]
    for runs_root in runs_roots:
        if not os.path.isdir(runs_root):
            continue
        for root, _dirs, files in os.walk(runs_root):
            if os.path.basename(root) == "weights" and "best.pt" in files:
                candidates.append(os.path.join(root, "best.pt"))

    for path in candidates:
        if os.path.isfile(path):
            return os.path.abspath(path)

    return DEFAULT_MODEL_PATH


def ensure_model_weights():
    """Train locally and create backend/best.pt when missing."""
    if os.path.isfile(DEFAULT_MODEL_PATH):
        return DEFAULT_MODEL_PATH

    if os.environ.get("AERIAL_SKIP_TRAIN") == "1":
        return None

    from train_model import build_and_train

    build_and_train()
    return DEFAULT_MODEL_PATH if os.path.isfile(DEFAULT_MODEL_PATH) else None


def model_setup_message(expected_path):
    return (
        "Trained weights (best.pt) not found and auto-training did not run.\n\n"
        f"Expected path:\n  {expected_path}\n\n"
        "Place dataset zips in dataset/ (dataset_human.zip, etc.) and restart, "
        "or run: python backend/train_model.py\n\n"
        "Set AERIAL_SKIP_TRAIN=1 only if you supply AERIAL_MODEL_PATH manually."
    )


def get_model():
    global model
    if model is not None:
        return model

    ensure_model_weights()

    path = resolve_model_path()
    if not os.path.isfile(path):
        raise FileNotFoundError(model_setup_message(path))

    from ultralytics import YOLO

    print(f"Loading YOLOv8 model from {path}")
    model = YOLO(path)
    return model


def ensure_dirs():
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(RUNS_DIR, exist_ok=True)


def allowed_file(filename):
    if not filename or "." not in filename:
        return False
    return filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def cleanup_runs():
    detect_root = os.path.join(RUNS_DIR, "detect")
    if os.path.isdir(detect_root):
        shutil.rmtree(detect_root, ignore_errors=True)


def is_video_filename(filename):
    return os.path.splitext(filename)[1].lower() in VIDEO_EXTENSIONS


def find_latest_output(original_filename):
    detect_root = os.path.join(RUNS_DIR, "detect")
    if not os.path.isdir(detect_root):
        return None

    stem = os.path.splitext(original_filename)[0]
    input_ext = os.path.splitext(original_filename)[1].lower()
    want_video = is_video_filename(original_filename)
    allowed_exts = VIDEO_EXTENSIONS if want_video else IMAGE_EXTENSIONS

    exact_matches = []
    stem_matches = []
    fallback = []

    for root, _dirs, files in os.walk(detect_root):
        for name in files:
            ext = os.path.splitext(name)[1].lower()
            if ext not in allowed_exts:
                continue
            path = os.path.join(root, name)
            if name == original_filename:
                exact_matches.append(path)
            elif os.path.splitext(name)[0] == stem:
                stem_matches.append(path)
            else:
                fallback.append(path)

    for group in (exact_matches, stem_matches, fallback):
        if not group:
            continue
        if want_video:
            mp4_first = [p for p in group if p.lower().endswith(".mp4")]
            if mp4_first:
                return max(mp4_first, key=os.path.getmtime)
        return max(group, key=os.path.getmtime)

    return None


@app.route("/health", methods=["GET"])
def health():
    path = resolve_model_path()
    dataset_zips = []
    dataset_dir = os.path.join(PROJECT_ROOT, "dataset")
    if os.path.isdir(dataset_dir):
        dataset_zips = [n for n in os.listdir(dataset_dir) if n.lower().endswith(".zip")]

    return jsonify({
        "status": "ok" if os.path.isfile(path) else "missing_model",
        "model_loaded": model is not None,
        "model_found": os.path.isfile(path),
        "model_path": path,
        "auto_train": os.environ.get("AERIAL_SKIP_TRAIN") != "1",
        "dataset_zips_found": len(dataset_zips),
    })


@app.route("/detect", methods=["POST"])
def detect():
    ensure_dirs()

    try:
        yolo = get_model()
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503

    upload = request.files.get("file") or request.files.get("video")
    if upload is None:
        return jsonify({"error": "No file provided. Use form field 'file' or 'video'."}), 400

    if upload.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not allowed_file(upload.filename):
        return jsonify({
            "error": "Invalid file type.",
            "allowed": sorted(ALLOWED_EXTENSIONS),
        }), 400

    filename = secure_filename(upload.filename)
    if not filename:
        return jsonify({"error": "Invalid filename."}), 400

    cleanup_runs()

    input_path = os.path.join(INPUT_DIR, filename)
    upload.save(input_path)

    predict_kwargs = {
        "source": input_path,
        "save": True,
        "save_frames": False,
        "save_txt": False,
        "conf": 0.4,
        "task": "detect",
        "device": inference_device(),
        "project": RUNS_DIR,
        "name": "detect",
        "exist_ok": True,
    }
    if is_video_filename(filename):
        predict_kwargs["vid_stride"] = 2

    print(f"Running detection on: {input_path}")
    try:
        yolo.predict(**predict_kwargs)
        print("Detection finished.")
    except Exception as exc:
        print(f"Detection error: {exc}")
        return jsonify({"error": f"Detection failed: {exc}"}), 500

    result_path = find_latest_output(filename)
    if not result_path:
        return jsonify({"error": "Detection output not found."}), 500

    mimetype = mimetypes.guess_type(result_path)[0] or "application/octet-stream"
    media_kind = "video" if is_video_filename(result_path) else "image"
    print(f"Returning result: {result_path} ({mimetype}, {media_kind})")

    response = send_file(
        result_path,
        mimetype=mimetype,
        as_attachment=False,
        download_name=os.path.basename(result_path),
    )
    response.headers["X-Media-Kind"] = media_kind
    return response


if __name__ == "__main__":
    # Required on Windows so YOLO training does not respawn this file as a worker.
    import multiprocessing
    multiprocessing.freeze_support()

    ensure_dirs()
    try:
        get_model()
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)

    print(f"Model: {resolve_model_path()}")
    print(f"Outputs: {OUTPUT_DIR}")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
