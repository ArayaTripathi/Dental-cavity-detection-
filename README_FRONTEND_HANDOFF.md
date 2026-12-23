
# Frontend handoff

- Load `cavity_best.pt` once in the backend process using `DentalCavityDetector`.
- For each uploaded radiograph, call `predict(image_path)`.
- Return JSON detections and the annotated PNG to the frontend.
- Do not retrain when a user uploads an image.
- Coordinates are pixel-space `[x1, y1, x2, y2]` relative to the original image.
- Confidence is the model score, not a calibrated probability of disease.
- This checkpoint is trained on the pediatric caries-segmentation source dataset; it is not validated for all ages.
- Have a dentist review outputs; do not present the model as a definitive diagnosis.
