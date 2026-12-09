import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import tensorflow as tf

from train_flowers import MODEL_PATH, REPORT_ENTRY, ROOT


def export():
    with ZipFile(MODEL_PATH) as archive:
        classes = json.loads(archive.read(REPORT_ENTRY))["classes"]
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    if len(classes) != model.output_shape[-1]:
        raise ValueError("Число выходов модели расходится с числом классов.")

    layers = tf.keras.layers
    training_only = (layers.RandomFlip, layers.RandomRotation, layers.RandomZoom, layers.Dropout)
    inference_model = tf.keras.Sequential([
        tf.keras.Input(shape=model.input_shape[1:], batch_size=1),
        *(layer for layer in model.layers if not isinstance(layer, training_only)),
    ])
    with TemporaryDirectory(dir=ROOT) as temp:
        folder = Path(temp)
        saved_model = folder / "saved_model"
        inference_model.export(saved_model, format="tf_saved_model", verbose=False)
        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model))
        bundle = folder / "model_litert.zip"
        with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("model.tflite", converter.convert())
            archive.writestr("classes.json", json.dumps(classes, ensure_ascii=False))
        destination = ROOT / bundle.name
        bundle.replace(destination)
    print(f"Модель для Render сохранена в {destination.name}.")


if __name__ == "__main__":
    export()
