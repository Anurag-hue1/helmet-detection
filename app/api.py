import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response

from src.detect import detect, draw

app = FastAPI(title="Helmet Detection API", version="1.0")


async def read_image(file: UploadFile):
    data = np.frombuffer(await file.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file")
    return img


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/detect")
async def detect_json(file: UploadFile = File(...), conf: float = 0.5):
    img = await read_image(file)
    dets = detect(img, conf)
    return {
        "detections": dets,
        "helmets": sum(d["class"] == "helmet" for d in dets),
        "violations": sum(d["class"] == "non-helmet" for d in dets),
    }


@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...), conf: float = 0.5):
    img = await read_image(file)
    out = draw(img, detect(img, conf))
    ok, png = cv2.imencode(".png", out)
    return Response(content=png.tobytes(), media_type="image/png")