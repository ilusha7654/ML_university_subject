import json
import os
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from threading import Lock
from zipfile import ZipFile

import numpy as np
import uvicorn
from ai_edge_litert.interpreter import Interpreter
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from PIL import Image

ROOT = Path(__file__).resolve().parent
LABELS = {"chair": "Стул", "backpack": "Рюкзак"}
MAX_UPLOAD = 10 * 1024 * 1024
MAX_PIXELS = 24_000_000


@asynccontextmanager
async def lifespan(app: FastAPI):
    with ZipFile(ROOT / "model_litert.zip") as archive:
        classes = json.loads(archive.read("classes.json"))
        model = Interpreter(model_content=archive.read("model.tflite"), num_threads=1)
    model.allocate_tensors()
    if len(classes) != model.get_output_details()[0]["shape"][-1]:
        raise ValueError("Число выходов модели расходится с числом классов.")
    app.state.model = model
    app.state.classes = classes
    app.state.model_lock = Lock()
    yield


app = FastAPI(title="Распознавание предметов", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "templates" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


def classify(photo, model, classes):
    input_details = model.get_input_details()[0]
    _, height, width, _ = input_details["shape"]
    try:
        with Image.open(BytesIO(photo), formats=("JPEG", "PNG")) as image:
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "Изображение должно быть не больше 24 мегапикселей.")
            rgb = image.convert("RGB")
            resized = rgb.resize((int(width), int(height)), Image.Resampling.BILINEAR)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise HTTPException(400, "Выберите читаемый JPG или PNG.") from error

    pixels = np.asarray(resized, dtype=input_details["dtype"])[np.newaxis]
    model.set_tensor(input_details["index"], pixels)
    model.invoke()
    scores = model.get_tensor(model.get_output_details()[0]["index"])[0]
    ranked = sorted(
        ({"class": name, "label": LABELS.get(name, name), "score": float(score)}
         for name, score in zip(classes, scores)),
        key=lambda item: item["score"],
        reverse=True,
    )
    return {**ranked[0], "scores": ranked}


def predict_photo(photo, state):
    # One interpreter is shared across requests. Bound peak image-decoding memory too.
    with state.model_lock:
        return classify(photo, state.model, state.classes)


@app.post("/predict")
async def predict(request: Request):
    photo = bytearray()
    async for chunk in request.stream():
        if len(photo) + len(chunk) > MAX_UPLOAD:
            raise HTTPException(413, "Максимальный размер файла — 10 МБ.")
        photo.extend(chunk)
    return await run_in_threadpool(predict_photo, bytes(photo), app.state)


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8080")))
