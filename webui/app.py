import io
import json
from pathlib import Path

import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image
from torchvision import transforms

from model import LightweightRiceNet

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
MODEL_PATHS = [
    ROOT_DIR / "best_lightweight_rice_model.pth",
    ROOT_DIR / "lightweight_rice_net_final.pth",
]
CLASS_FILE = APP_DIR / "class_names.json"

DEFAULT_CLASS_NAMES = [f"Class_{i}" for i in range(8)]


def load_class_names():
    if CLASS_FILE.exists():
        try:
            data = json.loads(CLASS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list) and all(isinstance(x, str) for x in data) and len(data) > 0:
                return data
        except json.JSONDecodeError:
            pass
    return DEFAULT_CLASS_NAMES


def find_model_path():
    for path in MODEL_PATHS:
        if path.exists():
            return path
    raise FileNotFoundError("No model file found in workspace root.")


def build_model(num_classes):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LightweightRiceNet(num_classes=num_classes)

    model_path = find_model_path()
    checkpoint = torch.load(model_path, map_location=device)

    state_dict = checkpoint
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    return model, device, model_path.name


def preprocess_image(file_bytes):
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    tensor = transform(image).unsqueeze(0)
    return image, tensor


def predict(image_tensor):
    with torch.no_grad():
        logits = MODEL(image_tensor.to(DEVICE))
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    top_indices = probs.argsort()[::-1][:3]
    predictions = [
        {
            "label": CLASS_NAMES[i],
            "confidence": float(probs[i]),
            "confidence_percent": round(float(probs[i]) * 100, 2),
        }
        for i in top_indices
    ]
    return predictions


CLASS_NAMES = load_class_names()
MODEL, DEVICE, MODEL_FILE = build_model(num_classes=len(CLASS_NAMES))

app = Flask(__name__)


@app.route("/")
def index():
    return render_template(
        "index.html",
        class_count=len(CLASS_NAMES),
        model_file=MODEL_FILE,
        class_names=CLASS_NAMES,
    )


@app.route("/predict", methods=["POST"])
def classify():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    try:
        _, tensor = preprocess_image(file.read())
        predictions = predict(tensor)
        return jsonify({
            "predictions": predictions,
            "best_label": predictions[0]["label"],
            "best_confidence": predictions[0]["confidence_percent"],
        })
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)
