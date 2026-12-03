from ultralytics import YOLO
import cv2

MODEL_PATH = "models/best.pt"
COLORS = {"helmet": (0, 200, 0), "non-helmet": (0, 0, 255)}  # BGR

_model = None


def get_model():
    global _model
    if _model is None:
        _model = YOLO(MODEL_PATH)
    return _model


def detect(image_bgr, conf=0.5):
    result = get_model().predict(image_bgr, conf=conf, imgsz=416, verbose=False)[0]
    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        detections.append({
            "class": result.names[int(box.cls[0])],
            "confidence": round(float(box.conf[0]), 3),
            "bbox": [round(x1), round(y1), round(x2), round(y2)],
        })
    return detections


def draw(image_bgr, detections):
    out = image_bgr.copy()
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        color = COLORS.get(d["class"], (255, 255, 0))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f'{d["class"]} {d["confidence"]:.2f}'
        cv2.putText(out, label, (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return out