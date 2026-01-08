import tensorflow as tf
from tensorflow.keras import layers, Model

def build_cnn_lstm(
    n_mels: int = 128,
    n_classes_skill: int = 3,
    n_classes_emotion: int = 4,
    regression_dim: int = 2,
    lstm_units: int = 128,
) -> Model:
    # Input: [frames, n_mels]
    inp = layers.Input(shape=(None, n_mels), name="logmel")
    x = layers.Lambda(lambda t: tf.expand_dims(t, axis=-1))(inp)  # [T, F, 1]

    # CNN encoder (time-frequency)
    for filters in [32, 64, 128]:
        x = layers.Conv2D(filters, (3, 3), padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPool2D(pool_size=(2, 2))(x)

    # Flatten freq+channel, keep time
    # x: [T', F', C] -> [T', F'*C]
    x = layers.Permute((1, 2, 3))(x)
    t = tf.shape(x)[1]
    x = layers.Reshape((-1, x.shape[2] * x.shape[3]))(x)

    x = layers.Bidirectional(layers.LSTM(lstm_units, return_sequences=False))(x)
    x = layers.Dropout(0.3)(x)

    out_skill = layers.Dense(n_classes_skill, activation="softmax", name="skill_level")(x)
    out_emotion = layers.Dense(n_classes_emotion, activation="softmax", name="emotion")(x)
    out_reg = layers.Dense(regression_dim, activation="linear", name="tech_metrics")(x)

    return Model(inputs=inp, outputs=[out_skill, out_emotion, out_reg], name="cnn_lstm_hybrid")
