const API_URL = "http://127.0.0.1:5000/detect";
const HEALTH_URL = "http://127.0.0.1:5000/health";

const fileInput = document.getElementById("media");
const dropzone = document.getElementById("dropzone");
const dropzoneBody = document.getElementById("dropzoneBody");
const detectBtn = document.getElementById("detectBtn");
const clearBtn = document.getElementById("clearBtn");
const btnSpinner = document.getElementById("btnSpinner");
const statusEl = document.getElementById("status");
const backendStatus = document.getElementById("backendStatus");
const inputPreviewWrap = document.getElementById("inputPreviewWrap");
const inputPreviewBox = document.getElementById("inputPreviewBox");
const fileName = document.getElementById("fileName");
const fileMeta = document.getElementById("fileMeta");
const fileBadge = document.getElementById("fileBadge");
const resultEmpty = document.getElementById("resultEmpty");
const resultContent = document.getElementById("resultContent");
const resultVideo = document.getElementById("resultVideo");
const resultImage = document.getElementById("resultImage");
const downloadBtn = document.getElementById("downloadBtn");
const scanOverlay = document.getElementById("scanOverlay");
const resultTimestamp = document.getElementById("resultTimestamp");
const cardInput = document.getElementById("cardInput");
const cardOutput = document.getElementById("cardOutput");
const steps = document.querySelectorAll(".step");

const IMAGE_EXT = /\.(jpe?g|png|gif|bmp|webp)$/i;
const VIDEO_EXT = /\.(mp4|avi|mov|mkv|webm)$/i;

let inputPreviewUrl = null;
let resultObjectUrl = null;
let selectedFile = null;

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function isImageFile(file) {
  return file && (file.type.startsWith("image/") || IMAGE_EXT.test(file.name));
}

function isVideoFile(file) {
  return file && (file.type.startsWith("video/") || VIDEO_EXT.test(file.name));
}

function getMediaKind(file, response) {
  const headerKind = response?.headers?.get("x-media-kind");
  if (headerKind === "video" || headerKind === "image") return headerKind;

  const contentType = (response?.headers?.get("content-type") || "").split(";")[0].trim();
  if (contentType.startsWith("image/")) return "image";
  if (contentType.startsWith("video/")) return "video";

  if (isVideoFile(file)) return "video";
  if (isImageFile(file)) return "image";
  return "image";
}

function setStep(activeStep) {
  steps.forEach((el) => {
    const n = Number(el.dataset.step);
    el.classList.remove("active", "done");
    if (n < activeStep) el.classList.add("done");
    if (n === activeStep) el.classList.add("active");
  });
}

function setStatus(message, type = "") {
  statusEl.textContent = message;
  statusEl.className = "status-bar" + (type ? ` ${type}` : "");
}

function setLoading(isLoading) {
  detectBtn.disabled = isLoading;
  fileInput.disabled = isLoading;
  btnSpinner.hidden = !isLoading;
  scanOverlay.hidden = !isLoading;
  scanOverlay.style.display = isLoading ? "flex" : "none";
  cardOutput.classList.toggle("processing", isLoading);

  const label = detectBtn.querySelector(".btn-label");
  label.textContent = isLoading ? "Analyzing…" : "Run detection";

  if (isLoading) {
    setStep(2);
    setStatus("YOLOv8 is processing your media…", "");
  }
}

function revokeUrl(url) {
  if (url) URL.revokeObjectURL(url);
}

function clearInputPreview() {
  revokeUrl(inputPreviewUrl);
  inputPreviewUrl = null;
  inputPreviewBox.innerHTML = "";
  inputPreviewWrap.hidden = true;
  fileName.textContent = "—";
  fileMeta.textContent = "—";
  fileBadge.hidden = true;
  clearBtn.hidden = true;
  selectedFile = null;
  dropzone.classList.remove("compact");
  cardInput.classList.remove("has-file");
  setStep(1);
}

function clearResult() {
  revokeUrl(resultObjectUrl);
  resultObjectUrl = null;
  resultImage.removeAttribute("src");
  resultVideo.removeAttribute("src");
  resultImage.hidden = true;
  resultVideo.hidden = true;
  resultContent.hidden = true;
  resultEmpty.hidden = false;
  downloadBtn.hidden = true;
  downloadBtn.removeAttribute("href");
  resultTimestamp.hidden = true;
  cardOutput.classList.remove("has-result");
}

function showInputPreview(file) {
  clearInputPreview();
  selectedFile = file;
  clearBtn.hidden = false;
  cardInput.classList.add("has-file");
  dropzone.classList.add("compact");

  const isVideo = isVideoFile(file);
  fileBadge.hidden = false;
  fileBadge.textContent = isVideo ? "VIDEO" : "IMAGE";
  fileBadge.className = "file-badge" + (isVideo ? " video" : "");

  const url = URL.createObjectURL(file);
  inputPreviewUrl = url;

  if (isVideo) {
    const video = document.createElement("video");
    video.src = url;
    video.muted = true;
    video.playsInline = true;
    video.controls = true;
    inputPreviewBox.appendChild(video);
  } else {
    const img = document.createElement("img");
    img.src = url;
    img.alt = "Input preview";
    inputPreviewBox.appendChild(img);
  }

  inputPreviewWrap.hidden = false;
  fileName.textContent = file.name;
  fileMeta.textContent = `${formatBytes(file.size)} · ${file.type || "local file"}`;
  setStep(1);
}

function showResult(blob, file, response) {
  clearResult();

  const kind = getMediaKind(file, response);
  const mime =
    response?.headers?.get("content-type")?.split(";")[0].trim() ||
    (kind === "video" ? "video/mp4" : "image/jpeg");

  const typedBlob = blob.type ? blob : new Blob([blob], { type: mime });
  resultObjectUrl = URL.createObjectURL(typedBlob);

  resultEmpty.hidden = true;
  resultEmpty.style.display = "none";
  resultContent.hidden = false;
  resultContent.style.display = "flex";
  cardOutput.classList.add("has-result");
  downloadBtn.hidden = false;

  downloadBtn.href = resultObjectUrl;
  downloadBtn.download =
    response?.headers?.get("content-disposition")?.match(/filename="?([^";]+)"?/)?.[1] ||
    (kind === "video" ? "detection_result.mp4" : "detection_result.jpg");

  const onSuccess = () => {
    setStatus("Detection complete — review output below.", "success");
    setStep(3);
    resultTimestamp.hidden = false;
    resultTimestamp.textContent = `Completed at ${new Date().toLocaleTimeString()}`;
  };

  if (kind === "video") {
    resultImage.hidden = true;
    resultImage.style.display = "none";
    resultVideo.hidden = false;
    resultVideo.style.display = "block";
    resultVideo.onloadeddata = onSuccess;
    resultVideo.onerror = () => {
      setStatus(
        "Video processed successfully. Preview unavailable — use Download.",
        "error"
      );
      setStep(3);
    };
    resultVideo.src = resultObjectUrl;
    resultVideo.load();
  } else {
    resultVideo.hidden = true;
    resultVideo.style.display = "none";
    resultImage.hidden = false;
    resultImage.style.display = "block";
    resultImage.onload = onSuccess;
    resultImage.onerror = () => setStatus("Could not display image result.", "error");
    resultImage.src = resultObjectUrl;
    if (resultImage.complete) {
      onSuccess();
    }
  }
}

async function checkBackend() {
  const label = backendStatus.querySelector(".status-text");
  try {
    const res = await fetch(HEALTH_URL);
    const data = await res.json();
    if (data.model_found) {
      backendStatus.className = "status-badge online";
      label.textContent = "Online · Model ready";
    } else {
      backendStatus.className = "status-badge online";
      label.textContent = "Online · Training may be needed";
    }
  } catch {
    backendStatus.className = "status-badge offline";
    label.textContent = "Offline · Start backend";
  }
}

function fetchWithTimeout(url, options, timeoutMs) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  return fetch(url, { ...options, signal: controller.signal }).finally(() =>
    clearTimeout(timer)
  );
}

async function upload() {
  const file = selectedFile || fileInput.files[0];
  if (!file) {
    setStatus("Choose an image or video to begin.", "error");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);

  const timeoutMs = isVideoFile(file) ? 600000 : 120000;

  setLoading(true);
  clearResult();

  try {
    const response = await fetchWithTimeout(
      API_URL,
      { method: "POST", body: formData },
      timeoutMs
    );

    const contentType = response.headers.get("content-type") || "";

    if (!response.ok) {
      let message = `Server error (${response.status})`;
      if (contentType.includes("application/json")) {
        const data = await response.json();
        if (data.error) message = data.error;
      }
      setStatus(message, "error");
      setStep(1);
      return;
    }

    const blob = await response.blob();
    if (!blob.size) {
      setStatus("Empty response from server.", "error");
      setStep(1);
      return;
    }

    if (contentType.includes("application/json")) {
      const text = await blob.text();
      try {
        const data = JSON.parse(text);
        setStatus(data.error || "Detection failed.", "error");
      } catch {
        setStatus("Unexpected server response.", "error");
      }
      setStep(1);
      return;
    }

    showResult(blob, file, response);
  } catch (err) {
    if (err.name === "AbortError") {
      setStatus("Detection timed out. Try a smaller image or shorter video.", "error");
    } else {
      setStatus("Backend unreachable. Start Flask first (see README).", "error");
    }
    setStep(1);
    console.error(err);
  } finally {
    setLoading(false);
    scanOverlay.hidden = true;
    scanOverlay.style.display = "none";
  }
}

function handleFile(file) {
  if (!file) return;
  if (!isImageFile(file) && !isVideoFile(file)) {
    setStatus("Unsupported file. Use PNG, JPG, or MP4/MOV.", "error");
    return;
  }
  showInputPreview(file);
  setStatus("Ready — click Run detection or press Ctrl+Enter.", "");
}

fileInput.addEventListener("change", () => handleFile(fileInput.files[0]));

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  const file = e.dataTransfer.files[0];
  if (file) {
    fileInput.files = e.dataTransfer.files;
    handleFile(file);
  }
});

detectBtn.addEventListener("click", upload);

clearBtn.addEventListener("click", () => {
  fileInput.value = "";
  clearInputPreview();
  clearResult();
  setStatus("", "");
});

document.addEventListener("keydown", (e) => {
  if (e.ctrlKey && e.key === "Enter" && !detectBtn.disabled) {
    upload();
  }
});

checkBackend();
setInterval(checkBackend, 15000);
