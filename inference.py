
from pathlib import Path
import cv2
from ultralytics import YOLO

class DentalCavityDetector:
    def __init__(self, weights_path, imgsz=1024, confidence=0.25, device="cpu"):
        self.model = YOLO(str(weights_path))
        self.imgsz = imgsz
        self.confidence = confidence
        self.device = device

    def predict(self, image_path):
        image_path = Path(image_path)
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        result = self.model.predict(
            source=image, imgsz=self.imgsz, conf=self.confidence,
            device=self.device, verbose=False
        )[0]
        detections = []
        annotated = image.copy()
        if result.boxes is not None:
            for i, box in enumerate(result.boxes, start=1):
                x1,y1,x2,y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
                score = float(box.conf[0])
                cv2.rectangle(annotated, (x1,y1), (x2,y2), (0,0,255), 2)
                cv2.putText(annotated, f"Cavity {i}: {score:.1%}",
                            (x1,max(20,y1-6)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0,0,255), 2)
                detections.append({
                    "finding_id": i, "label": "suspected_cavity",
                    "confidence": round(score,5),
                    "bbox_xyxy": [x1,y1,x2,y2],
                    "image_width": image.shape[1],
                    "image_height": image.shape[0]
                })
        return annotated, detections
