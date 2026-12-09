import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"
MODEL_PATH = ROOT / "model.keras"
REPORT_ENTRY = "flowers_report.json"
IMAGE_SIZE = (96, 96)
DEFAULT_EPOCHS = 10
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def dataset_summary():
    return {
        split: {
            folder.name: sum(
                photo.is_file() and photo.suffix.lower() in IMAGE_EXTENSIONS
                for photo in folder.rglob("*")
            )
            for folder in sorted((DATA / split).glob("*"))
            if folder.is_dir() and not folder.name.startswith(".")
        }
        for split in SPLITS
    }


def train(epochs=DEFAULT_EPOCHS, on_epoch=None, on_evaluate=None):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    counts = dataset_summary()
    class_names = list(counts["train"])
    if len(class_names) < 2:
        raise ValueError("Добавьте как минимум два класса в dataset/train.")
    if any(list(counts[split]) != class_names or not all(counts[split].values())
           for split in SPLITS):
        raise ValueError("В train, val и test нужны одинаковые папки классов с изображениями.")

    keras.utils.set_random_seed(42)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    datasets = [
        keras.utils.image_dataset_from_directory(
            DATA / split,
            class_names=class_names,
            image_size=IMAGE_SIZE,
            batch_size=16,
            shuffle=split == "train",
            seed=42,
            verbose=False,
        ).with_options(options)
        for split in SPLITS
    ]
    train_ds, val_ds, test_ds = datasets

    model = keras.Sequential([
        keras.Input(shape=(*IMAGE_SIZE, 3)),
        # Keras applies these transformations only when fitting the model.
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.035),
        layers.RandomZoom(0.08),
        layers.Rescaling(1 / 255),
        layers.Conv2D(16, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(48, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(3),
        layers.Flatten(),
        layers.Dense(32, activation="relu", kernel_regularizer=keras.regularizers.L2(0.0005)),
        layers.Dropout(0.35),
        layers.Dense(len(class_names), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    history = []

    def record_epoch(index, logs):
        row = {"epoch": index + 1, **{key: float(value) for key, value in logs.items()}}
        history.append(row)
        if on_epoch:
            on_epoch(row)

    callback = keras.callbacks.LambdaCallback(on_epoch_end=record_epoch)
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss", mode="min", patience=4, restore_best_weights=True
    )
    model.fit(
        train_ds, validation_data=val_ds, epochs=epochs,
        callbacks=[callback, early_stopping], verbose=0,
    )
    if on_evaluate:
        on_evaluate()
    metrics = model.evaluate(test_ds, return_dict=True, verbose=0)
    report = {
        "classes": class_names,
        "epochs": epochs,
        "best_epoch": early_stopping.best_epoch + 1,
        "history": history,
        "test_accuracy": float(metrics["accuracy"]),
        "test_count": sum(counts["test"].values()),
    }

    # Publish weights and class ordering together, after test evaluation.
    with TemporaryDirectory(dir=ROOT) as temp:
        candidate = Path(temp) / MODEL_PATH.name
        model.save(candidate)
        with ZipFile(candidate, "a") as archive:
            archive.writestr(REPORT_ENTRY, json.dumps(report, ensure_ascii=False))
        candidate.replace(MODEL_PATH)
    return model, report


if __name__ == "__main__":
    def show_epoch(row):
        print(f"Эпоха {row['epoch']}: train {row['accuracy']:.1%}, val {row['val_accuracy']:.1%}", flush=True)

    _, result = train(on_epoch=show_epoch)
    print(f"Сохранены веса эпохи {result['best_epoch']} по минимальной ошибке на валидации.")
    print(f"Тестовая точность: {result['test_accuracy']:.1%}. Модель сохранена в {MODEL_PATH.name}.")
