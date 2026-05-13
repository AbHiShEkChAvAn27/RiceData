const imageInput = document.getElementById("imageInput");
const predictBtn = document.getElementById("predictBtn");
const preview = document.getElementById("preview");
const previewWrap = document.getElementById("previewWrap");
const statusText = document.getElementById("statusText");
const topResult = document.getElementById("topResult");
const bars = document.getElementById("bars");
const dropzone = document.getElementById("dropzone");

let selectedFile = null;

function setPreview(file) {
  const reader = new FileReader();
  reader.onload = () => {
    preview.src = reader.result;
    previewWrap.classList.add("show");
  };
  reader.readAsDataURL(file);
}

function clearBars() {
  bars.innerHTML = "";
}

function renderBars(predictions) {
  clearBars();
  predictions.forEach((p) => {
    const row = document.createElement("div");
    row.className = "bar";

    const label = document.createElement("div");
    label.className = "bar-label";
    label.innerHTML = `<span>${p.label}</span><span>${p.confidence_percent}%</span>`;

    const fill = document.createElement("div");
    fill.className = "bar-fill";

    row.appendChild(label);
    row.appendChild(fill);
    bars.appendChild(row);

    requestAnimationFrame(() => {
      fill.style.width = `${p.confidence_percent}%`;
    });
  });
}

async function runPrediction() {
  if (!selectedFile) {
    return;
  }

  statusText.textContent = "Analyzing image...";
  predictBtn.disabled = true;
  topResult.classList.add("hidden");
  clearBars();

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const res = await fetch("/predict", {
      method: "POST",
      body: formData,
    });

    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.error || "Request failed");
    }

    statusText.textContent = "Prediction complete.";
    topResult.textContent = `Best Match: ${data.best_label} (${data.best_confidence}%)`;
    topResult.classList.remove("hidden");

    renderBars(data.predictions);
  } catch (err) {
    statusText.textContent = `Error: ${err.message}`;
  } finally {
    predictBtn.disabled = false;
  }
}

imageInput.addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (!file) {
    return;
  }

  selectedFile = file;
  setPreview(file);
  predictBtn.disabled = false;
  statusText.textContent = "Image ready. Click classify.";
});

predictBtn.addEventListener("click", runPrediction);

dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropzone.classList.add("drag-over");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("drag-over");
});

dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("drag-over");

  if (!event.dataTransfer.files.length) {
    return;
  }

  const file = event.dataTransfer.files[0];
  if (!file.type.startsWith("image/")) {
    statusText.textContent = "Please drop an image file.";
    return;
  }

  selectedFile = file;
  imageInput.files = event.dataTransfer.files;
  setPreview(file);
  predictBtn.disabled = false;
  statusText.textContent = "Image ready. Click classify.";
});
