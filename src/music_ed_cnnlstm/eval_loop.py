import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, accuracy_score
from .data import read_manifest, make_dataset

def evaluate(checkpoint: str, manifest: str, batch_size: int = 16) -> dict:
    df = read_manifest(manifest)
    ds = make_dataset(df, batch_size=batch_size, shuffle=False)

    model = tf.keras.models.load_model(checkpoint)

    y_skill_true, y_emotion_true = [], []
    y_skill_pred, y_emotion_pred = [], []
    y_reg_true, y_reg_pred = [], []

    for x, y in ds:
        ps, pe, pr = model.predict(x, verbose=0)
        y_skill_true.extend(np.argmax(y["skill_level"].numpy(), axis=1))
        y_emotion_true.extend(np.argmax(y["emotion"].numpy(), axis=1))
        y_skill_pred.extend(np.argmax(ps, axis=1))
        y_emotion_pred.extend(np.argmax(pe, axis=1))
        y_reg_true.append(y["tech_metrics"].numpy())
        y_reg_pred.append(pr)

    y_reg_true = np.concatenate(y_reg_true, axis=0)
    y_reg_pred = np.concatenate(y_reg_pred, axis=0)

    metrics = {
        "skill_acc": float(accuracy_score(y_skill_true, y_skill_pred)),
        "skill_f1_macro": float(f1_score(y_skill_true, y_skill_pred, average="macro")),
        "emotion_acc": float(accuracy_score(y_emotion_true, y_emotion_pred)),
        "emotion_f1_macro": float(f1_score(y_emotion_true, y_emotion_pred, average="macro")),
        "tech_mae": float(np.mean(np.abs(y_reg_true - y_reg_pred))),
    }
    return metrics
