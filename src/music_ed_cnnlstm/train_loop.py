import os
import json
import tensorflow as tf
from .utils import ensure_dir, set_seed
from .model import build_cnn_lstm
from .data import read_manifest, make_dataset

def train_from_config(cfg: dict) -> str:
    set_seed(int(cfg.get("seed", 42)))
    out_dir = cfg["output_dir"]
    ensure_dir(out_dir)

    train_df = read_manifest(cfg["data"]["train_manifest"])
    val_df = read_manifest(cfg["data"]["val_manifest"])

    train_ds = make_dataset(train_df, batch_size=int(cfg["train"]["batch_size"]), shuffle=True)
    val_ds = make_dataset(val_df, batch_size=int(cfg["train"]["batch_size"]), shuffle=False)

    model = build_cnn_lstm(
        n_mels=int(cfg["model"].get("n_mels", 128)),
        n_classes_skill=int(cfg["model"].get("n_classes_skill", 3)),
        n_classes_emotion=int(cfg["model"].get("n_classes_emotion", 4)),
        regression_dim=int(cfg["model"].get("regression_dim", 2)),
        lstm_units=int(cfg["model"].get("lstm_units", 128)),
    )

    losses = {
        "skill_level": tf.keras.losses.CategoricalCrossentropy(),
        "emotion": tf.keras.losses.CategoricalCrossentropy(),
        "tech_metrics": tf.keras.losses.MeanSquaredError(),
    }
    loss_weights = cfg["train"].get("loss_weights", {"skill_level":1.0, "emotion":1.0, "tech_metrics":0.5})

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(cfg["train"]["lr"])),
        loss=losses,
        loss_weights=loss_weights,
        metrics={
            "skill_level": [tf.keras.metrics.CategoricalAccuracy(name="acc")],
            "emotion": [tf.keras.metrics.CategoricalAccuracy(name="acc")],
            "tech_metrics": [tf.keras.metrics.MeanAbsoluteError(name="mae")],
        }
    )

    ckpt_path = os.path.join(out_dir, "best.keras")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.CSVLogger(os.path.join(out_dir, "train_log.csv")),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=int(cfg["train"].get("patience", 10)), restore_best_weights=True),
    ]

    with open(os.path.join(out_dir, "config_used.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    model.fit(train_ds, validation_data=val_ds, epochs=int(cfg["train"]["epochs"]), callbacks=callbacks)
    return ckpt_path
