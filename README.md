# Aerial Defense System

A desktop app that detects aerial threats in images and videos using **YOLOv8**. You upload a file in a modern Electron UI, Flask runs inference on your machine, and you get back an annotated image or video — no Google Colab, no Google Drive, everything local.

**What it can detect (4 classes):**

| Class | Description |
|-------|-------------|
| Soldier | Military personnel |
| Civilian | Non-combatants |
| Drone | Fixed-wing / larger UAV |
| Quadcopter | Rotary-wing UAV |

---

## How it works (the short version)

Think of it as two programs talking to each other:

```
You (Electron app)  →  upload file  →  Flask API  →  YOLOv8  →  annotated file  →  back to you
```

1. **Electron** — the window you click around in  
2. **Flask** (`backend/app.py`) — receives uploads, runs the model, sends results  
3. **YOLOv8** — the AI that draws boxes and labels on your media  

The trained weights live in `backend/best.pt`. If that file doesn’t exist yet, the backend can **train it for you** from the dataset zips in `dataset/` (first run takes a while).

---

## What you need before starting

### Hardware

- **Windows 10/11** (this guide is written for Windows; the code can work elsewhere with small path tweaks)
- **NVIDIA GPU strongly recommended** (e.g. RTX 3050). Training and video detection are painful on CPU alone
- **~8 GB+ RAM**; **4 GB VRAM** is tight — use a smaller batch size if you hit memory errors
- **Disk space**: a few GB for the Python venv, dataset extracts, and training outputs

### Software

| Tool | Why |
|------|-----|
| **Python 3.12** | Python 3.14 only has CPU-only PyTorch; GPU needs 3.12 + CUDA wheels |
| **Node.js + npm** | For the Electron desktop app |
| **NVIDIA drivers** | So CUDA can see your GPU (`nvidia-smi` should work in CMD) |

You do **not** need Colab, Google Drive, or an internet connection after setup (except the first download of dependencies and `yolov8n.pt`).

---

## Project layout

```
AerialDefenseSystem/
├── backend/
│   ├── app.py              # Flask API (detect endpoint)
│   ├── train_model.py      # Dataset prep + YOLOv8 training
│   ├── setup_gpu.ps1       # One-click GPU Python venv setup
│   ├── best.pt             # Your trained model (created by training)
│   ├── venv/               # Python 3.12 + CUDA PyTorch (create via setup)
│   ├── outputs/            # Uploads + detection results
│   └── training_runs/      # Training logs and checkpoints
├── electron/
│   ├── main.js             # Electron window
│   ├── index.html          # UI
│   ├── renderer.js         # Upload + display logic
│   └── styles.css          # UI styling
├── dataset/                # Put your dataset ZIPs here
│   ├── dataset_human.zip.zip
│   ├── dataset_drone.zip.zip
│   └── dataset_quad.zip.zip
├── test_images/            # Optional: files to try detection on
├── test_videos/
└── colab/                  # Old Colab notebook (not used at runtime)
```

---

## One-time setup

Do this once on a new machine (or after cloning the repo).

### Step 1 — Open a terminal at the project folder

**Command Prompt:**

```cmd
cd /d C:\Users\Christian\Documents\CSC_126_FINALS\AerialDefenseSystem
```

(Change the path if your folder lives somewhere else.)

### Step 2 — Create the GPU Python environment

This installs **Python 3.12** (if needed), creates `backend\venv`, and installs **CUDA-enabled PyTorch** plus Flask and Ultralytics.

**PowerShell:**

```powershell
powershell -ExecutionPolicy Bypass -File backend\setup_gpu.ps1
```

When it finishes, you should see something like:

```text
cuda True
gpu NVIDIA GeForce RTX ...
```

**Verify manually:**

```cmd
backend\venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

If that prints `True`, you’re good. If `False`, don’t use plain `python` — always use `backend\venv\Scripts\python.exe`.

### Step 3 — Install Electron dependencies

```cmd
cd electron
npm install
cd ..
```

### Step 4 — Confirm dataset zips are present

You need these (names can vary slightly; the trainer looks for `human`, `drone`, `quad` in the filename):

- `dataset\dataset_human.zip.zip` (or similar)
- `dataset\dataset_drone.zip.zip`
- `dataset\dataset_quad.zip.zip`

Without them, automatic training on first run will fail.

---

## Running the system (every time)

You need **two terminals** open. Start the backend first, then the app.

### Terminal 1 — Backend (Flask + YOLO)

```cmd
cd /d C:\Users\Christian\Documents\CSC_126_FINALS\AerialDefenseSystem
backend\venv\Scripts\python.exe backend\app.py
```

**What to expect:**

- First launch **without** `backend\best.pt`: it will extract datasets, **train YOLOv8 on your GPU**, then save `best.pt`. Grab coffee — this can take a while.
- Later launches: it loads `best.pt` and starts quickly.

Wait until you see:

```text
 * Running on http://127.0.0.1:5000
```

Leave this window open. Closing it stops detection.

**Quick health check** (optional, second CMD window):

```cmd
curl http://127.0.0.1:5000/health
```

### Terminal 2 — Desktop app (Electron)

```cmd
cd /d C:\Users\Christian\Documents\CSC_126_FINALS\AerialDefenseSystem\electron
npm start
```

### Using the app

1. Check the top-right badge: **“Backend online · Model ready”** is what you want.
2. **Drop or browse** for an image (PNG, JPG, …) or video (MP4, MOV, …).
3. You’ll see a preview on the left.
4. Click **Run detection**.
5. The annotated result appears on the right. Use **Download result** if the video preview doesn’t play in the browser engine (codec quirks — the file itself is usually fine).

---

## Training the model on your own

Normally you don’t need a separate step — `app.py` trains automatically if `best.pt` is missing. To train manually:

```cmd
cd /d C:\Users\Christian\Documents\CSC_126_FINALS\AerialDefenseSystem
backend\venv\Scripts\python.exe backend\train_model.py
```

Training uses **YOLOv8n** (`yolov8n.pt`) as the starting checkpoint and saves the best weights to `backend\best.pt`.

**Useful environment variables:**

| Variable | Default | What it does |
|----------|---------|----------------|
| `AERIAL_TRAIN_EPOCHS` | `10` (GPU) | More epochs = longer train, often better accuracy |
| `AERIAL_TRAIN_BATCH` | `8` (GPU) | Lower this (e.g. `4`) if you run out of VRAM |
| `AERIAL_DEVICE` | `0` | Which GPU index to use |
| `AERIAL_ALLOW_CPU` | off | Set to `1` only if you must train without CUDA |
| `AERIAL_SKIP_TRAIN` | off | Set to `1` if you already have `best.pt` and don’t want auto-train |
| `AERIAL_DATA_DIR` | auto | Custom folder for extracted/training data |

**Example — safer settings for a 4 GB GPU:**

```cmd
set AERIAL_TRAIN_BATCH=4
set AERIAL_TRAIN_EPOCHS=10
backend\venv\Scripts\python.exe backend\train_model.py
```

Extracted data on Windows is stored under:

`%LOCALAPPDATA%\AerialDefenseSystem\dataset\`

(so long filenames from the zips don’t break Windows path limits).

---

## API reference (if you want to test without Electron)

**Health check**

```http
GET http://127.0.0.1:5000/health
```

**Run detection**

```http
POST http://127.0.0.1:5000/detect
Content-Type: multipart/form-data
Field name: file  (or video)
```

Returns the annotated image or video file as the response body.

---

## Troubleshooting (real problems we’ve hit)

### “CUDA: False” or GPU not used

You’re probably running **system Python 3.14** instead of the venv:

```cmd
backend\venv\Scripts\python.exe backend\app.py
```

Not:

```cmd
python backend\app.py
```

### `WinError 1455` / paging file too small

Your GPU or virtual memory is under pressure.

- Close other apps (games, many browser tabs, etc.)
- Use `set AERIAL_TRAIN_BATCH=4` before starting
- Increase Windows virtual memory: **Settings → System → About → Advanced system settings → Performance → Advanced → Virtual memory**

### Training warning: detect/segment mixed dataset

The project normalizes labels to **detection-only** automatically. If you still see issues, delete the merged dataset and let it rebuild:

```text
%LOCALAPPDATA%\AerialDefenseSystem\dataset\combined_dataset
```

Then run training again.

### Video says “could not play” but you uploaded MP4

YOLO sometimes used to return a **frame image** instead of the full video. The backend now prefers `.mp4` outputs and disables per-frame saves. If preview still fails, click **Download result** — the MP4 is often fine; Electron’s player is picky about codecs. H.264 MP4 usually works best.

### Electron: “Could not reach Flask backend”

1. Is Terminal 1 still running?
2. Do you see `Running on http://127.0.0.1:5000`?
3. Try `curl http://127.0.0.1:5000/health` in CMD.

### `npm` / `package.json` errors in `electron/`

From the `electron` folder:

```cmd
npm install
```

The `package.json` must be valid JSON (name, version, main, scripts, dependencies).

### `best.pt` not found after training

Check:

```text
backend\training_runs\train\weights\best.pt
```

If it exists there but not in `backend\`, copy it:

```cmd
copy backend\training_runs\train\weights\best.pt backend\best.pt
```

### Detection is very slow

- First inference after startup loads the model — expect a delay.
- **Video** is slower than images (many frames).
- Make sure the backend log shows GPU use, not CPU.

---

## Tips for demos and finals

1. **Pre-train once** before your presentation so you’re not waiting on training live.
2. Keep **test_images** and **test_videos** with short, clear clips that show drones or soldiers well.
3. Start **backend first**, wait for “Model ready”, then **npm start**.
4. If Wi‑Fi is required in the room, note that the first `yolov8n.pt` download needs internet; after that you can run offline.
5. The UI shows backend status — if it’s red, fix Terminal 1 before blaming the model.

---

## Tech stack (for documentation / reports)

| Layer | Technology |
|-------|------------|
| Object detection | YOLOv8 (Ultralytics) |
| API | Flask |
| Desktop UI | Electron |
| Deep learning | PyTorch (CUDA 12.4) |
| Vision I/O | OpenCV |

---

## Old Colab workflow

The `colab/` folder is kept for reference only. The live system does **not** mount Google Drive or use `/content/...` paths. Everything runs from this repo on your PC.

---

## Quick command cheat sheet

```cmd
:: One-time GPU setup
powershell -ExecutionPolicy Bypass -File backend\setup_gpu.ps1

:: One-time Electron setup
cd electron && npm install && cd ..

:: Run backend (keep open)
backend\venv\Scripts\python.exe backend\app.py

:: Run desktop app (second terminal)
cd electron && npm start

:: Train only
backend\venv\Scripts\python.exe backend\train_model.py
```

---

If something still breaks after trying the steps above, check the **backend terminal** first — it usually prints the real error (missing zip, CUDA, path to `best.pt`, or detection output). The Electron window only sees what Flask returns.

Good luck with your deployment — you’ve got a full local pipeline from dataset zip to desktop detection, which is exactly what this project was refactored to do.
