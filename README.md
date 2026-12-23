# Dental Panoramic X-Ray Cavity Detection

Web application for preprocessing dental panoramic radiographs and running YOLO11s cavity detection (`cavity_best.pt`).

## Features
- **X-Ray Preprocessing**: Grayscale standardization, configurable CLAHE contrast enhancement, 1%–99% percentile contrast stretch, and edge-preserving denoising (`bilateral`, `gaussian`, `median`).
- **Model Inference**: Loads `cavity_best.pt` via `DentalCavityDetector` (`inference.py`) with adjustable confidence threshold.
- **Interactive Frontend**: Drag-and-drop upload, Prediction / Preprocessed / Original / Side-by-Side views, interactive bounding-box highlighting, and PNG/JSON exports.

## Setup & Run
```bash
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```
Then open `http://127.0.0.1:8000` in your browser.

## Clinical Notice
- Confidence is a model score, not a calibrated probability of disease.
- Trained on a pediatric panoramic caries-segmentation dataset; all-age generalization is not established.
- Have a licensed dentist review outputs; do not use as a definitive diagnosis.
