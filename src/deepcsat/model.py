"""Keras model factory.

Preprocessing (StringLookup, TextVectorization, Normalization) lives *inside*
the network, so a single .keras file takes engineered features straight from
`features.to_model_inputs` - nothing extra to pickle for deployment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import keras
from keras import layers, regularizers

from .config import CAT_COLS, HIGHCARD_COLS, NUM_COLS, TEXT_COL


def build_vocabs(feats: pd.DataFrame, min_count: int = 15) -> dict:
    """Category vocabularies from the *training* split only.

    Levels seen fewer than `min_count` times fall into the OOV bucket, which
    stops the net memorising rare agents / cities.
    """
    vocabs = {}
    for col in CAT_COLS:
        vc = feats[col].value_counts()
        vocabs[col] = sorted(vc[vc >= min_count].index.astype(str).tolist())
    return vocabs


def build_text_vocab(texts: pd.Series, max_tokens: int = 4000, min_count: int = 3) -> list:
    counts = texts.str.split().explode().dropna().value_counts()
    counts = counts[counts >= min_count]
    return counts.index[: max_tokens - 2].tolist()


def embedding_dim(n_levels: int) -> int:
    """Rule of thumb from the entity-embeddings paper: ~ min(50, (n+1)//2), kept small."""
    return int(min(24, max(4, round(1.6 * n_levels ** 0.4))))


def build_model(
    vocabs: dict,
    num_mean: np.ndarray,
    num_var: np.ndarray,
    text_vocab: list | None = None,
    embed_highcard: bool = True,
    hidden_units: tuple = (256, 128, 64),
    dropout: float = 0.3,
    l2: float = 1e-5,
    learning_rate: float = 1e-3,
    text_embed_dim: int = 32,
    text_seq_len: int = 30,
    emb_scale: float = 1.0,
    n_classes: int = 5,
    name: str = "deepcsat",
) -> keras.Model:
    inputs, encoded = {}, []

    for col in CAT_COLS:
        inp = keras.Input(shape=(1,), dtype="string", name=col)
        inputs[col] = inp
        vocab = vocabs[col]
        if embed_highcard and col in HIGHCARD_COLS:
            idx = layers.StringLookup(vocabulary=vocab, num_oov_indices=1, name=f"{col}_lookup")(inp)
            dim = max(2, int(embedding_dim(len(vocab) + 1) * emb_scale))
            emb = layers.Embedding(len(vocab) + 1, dim, embeddings_regularizer=regularizers.l2(1e-4),
                                   name=f"{col}_emb")(idx)
            encoded.append(layers.Flatten(name=f"{col}_flat")(emb))
        else:
            encoded.append(layers.StringLookup(vocabulary=vocab, num_oov_indices=1,
                                               output_mode="one_hot", name=f"{col}_onehot")(inp))

    num_in = keras.Input(shape=(len(NUM_COLS),), dtype="float32", name="numeric")
    inputs["numeric"] = num_in
    encoded.append(layers.Normalization(mean=num_mean, variance=num_var, name="num_norm")(num_in))

    if text_vocab is not None:
        txt_in = keras.Input(shape=(1,), dtype="string", name=TEXT_COL)
        inputs[TEXT_COL] = txt_in
        vec = layers.TextVectorization(vocabulary=text_vocab, output_sequence_length=text_seq_len,
                                       standardize=None, ngrams=None, name="text_vec")
        tokens = layers.Reshape((text_seq_len,))(vec(layers.Reshape(())(txt_in)))
        emb = layers.Embedding(len(text_vocab) + 2, text_embed_dim, name="text_emb")(tokens)
        avg = layers.GlobalAveragePooling1D(name="text_avg")(emb)
        conv = layers.Conv1D(text_embed_dim, 3, padding="same", activation="relu", name="text_conv")(emb)
        mx = layers.GlobalMaxPooling1D(name="text_max")(conv)
        txt = layers.Concatenate(name="text_concat")([avg, mx])
        txt = layers.Dense(32, activation="relu", name="text_dense")(txt)
        encoded.append(layers.Dropout(dropout / 2, name="text_drop")(txt))

    x = layers.Concatenate(name="all_features")(encoded)
    for i, units in enumerate(hidden_units):
        x = layers.Dense(units, kernel_regularizer=regularizers.l2(l2), name=f"dense_{i}")(x)
        x = layers.BatchNormalization(name=f"bn_{i}")(x)
        x = layers.Activation("relu", name=f"relu_{i}")(x)
        x = layers.Dropout(dropout, name=f"drop_{i}")(x)
    out = layers.Dense(n_classes, activation="softmax", name="csat")(x)

    model = keras.Model(inputs, out, name=name)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def class_weights(y: np.ndarray, power: float = 0.5) -> dict:
    """Softened inverse-frequency weights (power=1 is fully balanced, 0 is none)."""
    counts = np.bincount(y, minlength=5).astype(float)
    w = (counts.sum() / (len(counts) * counts)) ** power
    w = w / (w * counts).sum() * counts.sum()        # keep the average weight at 1
    return {i: float(v) for i, v in enumerate(w)}


def callbacks(patience: int = 5):
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
    ]


def subset_inputs(inputs: dict, model: keras.Model) -> dict:
    """Pass only the inputs a given model actually declares."""
    names = set(model.input.keys()) if isinstance(model.input, dict) else {t.name for t in model.inputs}
    return {k: v for k, v in inputs.items() if k in names}


def make_dataset(inputs: dict, y=None, sample_weight=None, batch_size: int = 512,
                 shuffle: bool = False, seed: int = 42):
    """tf.data pipeline - Keras 3 won't take numpy object (string) arrays directly."""
    import tensorflow as tf

    x = {k: tf.constant(v.astype(str)) if v.dtype == object else tf.constant(v) for k, v in inputs.items()}
    parts = (x,) if y is None else (x, y) if sample_weight is None else (x, y, sample_weight)
    ds = tf.data.Dataset.from_tensor_slices(parts if len(parts) > 1 else parts[0])
    if shuffle:
        ds = ds.shuffle(min(len(next(iter(inputs.values()))), 100_000), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def sample_weights(y: np.ndarray, weights: dict) -> np.ndarray:
    return np.array([weights[int(c)] for c in y], dtype="float32")


def predict_proba(model: keras.Model, inputs: dict, batch_size: int = 2048) -> np.ndarray:
    return model.predict(make_dataset(subset_inputs(inputs, model), batch_size=batch_size), verbose=0)
