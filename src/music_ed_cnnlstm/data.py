import os
import pandas as pd
import numpy as np
import tensorflow as tf

def read_manifest(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"feature_path", "skill_label", "emotion_label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {missing}")
    return df

def make_dataset(df: pd.DataFrame, batch_size: int = 16, shuffle: bool = True) -> tf.data.Dataset:
    paths = df["feature_path"].astype(str).values
    y_skill = df["skill_label"].astype(int).values
    y_emotion = df["emotion_label"].astype(int).values
    # optional regression targets
    if "tech_0" in df.columns and "tech_1" in df.columns:
        y_reg = df[["tech_0","tech_1"]].astype(float).values
    else:
        y_reg = np.zeros((len(df), 2), dtype=np.float32)

    def _load(p, ys, ye, yr):
        feat = np.load(p.decode("utf-8")).astype(np.float32)  # [n_mels, frames] or [frames, n_mels]
        if feat.shape[0] == 128:
            feat = feat.T  # [frames, n_mels]
        return feat, (ys, ye, yr)

    def _tf_load(p, ys, ye, yr):
        feat, targets = tf.numpy_function(_load, [p, ys, ye, yr], [tf.float32, (tf.int64, tf.int64, tf.float32)])
        feat.set_shape([None, 128])
        targets[0].set_shape([])
        targets[1].set_shape([])
        targets[2].set_shape([2])
        return feat, {"skill_level": tf.one_hot(targets[0], 3), "emotion": tf.one_hot(targets[1], 4), "tech_metrics": targets[2]}

    ds = tf.data.Dataset.from_tensor_slices((paths, y_skill, y_emotion, y_reg))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(df), 2048), reshuffle_each_iteration=True)
    ds = ds.map(_tf_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.padded_batch(batch_size, padded_shapes=([None, 128], {"skill_level":[3], "emotion":[4], "tech_metrics":[2]}))
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds
