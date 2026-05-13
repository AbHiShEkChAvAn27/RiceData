# Rice Classification UI

Modern Flask UI for your trained `LightweightRiceNet` model.

## Run

1. Open terminal in this folder:

```powershell
cd webui
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Start app:

```powershell
python app.py
```

4. Open:

- http://127.0.0.1:7860

## Model files expected

The app auto-detects one of these model files in the workspace root:

- `best_lightweight_rice_model.pth`
- `lightweight_rice_net_final.pth`

## Class names

Edit `class_names.json` and replace the placeholder names with your real rice class labels.
The number of labels must match the model output classes.
