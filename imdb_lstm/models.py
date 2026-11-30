"""The three architectures, unchanged from CIE-3 except for three additions shared
by all of them: an optional pretrained embedding, spatial dropout on the
embeddings, and a second head that predicts the 1-10 star rating.

    token ids -> embedding -> spatial dropout -> encoder -> dropout -> sentiment head
                                                                     -> rating head
    encoder:  lstm              LSTM, last state
              bilstm            BiLSTM, last states of both directions
              bilstm_attention  BiLSTM, every state, pooled by additive attention
"""

from __future__ import annotations

import keras
import numpy as np
from keras import layers, ops

from imdb_lstm import ARCHITECTURES


@keras.saving.register_keras_serializable(package="imdb_lstm")
class AttentionPooling(layers.Layer):
    """Additive attention that pools a (batch, T, d) sequence into a (batch, d) vector.

    score_t = v^T tanh(W h_t + b); alpha = softmax over the non-padding steps;
    context = sum_t alpha_t h_t. Returns (context, alpha) so alpha can be shown.
    Same layer as CIE-3: with d = 256 it adds 16,512 weights.
    """

    def __init__(self, units: int = 64, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.W = layers.Dense(units, activation="tanh", name="W")
        self.v = layers.Dense(1, use_bias=False, name="v")
        self.supports_masking = True

    def build(self, input_shape):
        self.W.build(input_shape)
        self.v.build(tuple(input_shape[:-1]) + (self.units,))

    def call(self, h, mask=None):
        scores = ops.squeeze(self.v(self.W(h)), axis=-1)                      # (batch, T)
        if mask is not None:                                                   # padding -> 0
            scores = ops.where(mask, scores, ops.full_like(scores, -1e9))
        alpha = ops.softmax(scores, axis=-1)
        context = ops.sum(h * ops.expand_dims(alpha, -1), axis=1)
        return context, alpha

    def compute_mask(self, inputs, mask=None):
        return None

    def get_config(self):
        return {**super().get_config(), "units": self.units}


def build_model(
    arch: str,
    vocab_size: int,
    max_len: int,
    embed_dim: int = 300,
    hidden: int = 128,
    attn_units: int = 64,
    dropout: float = 0.4,
    spatial_dropout: float = 0.2,
    embedding_matrix: np.ndarray | None = None,
    rating_weight: float = 0.5,
    lr: float = 1e-3,
    clipnorm: float = 1.0,
    compile: bool = True,
) -> keras.Model:
    """A compiled model with outputs ``sentiment`` (P(positive)) and ``rating``
    ((stars - 1) / 9, so 0 = 1 star and 1 = 10 stars)."""
    if arch not in ARCHITECTURES:
        raise ValueError(f"arch must be one of {ARCHITECTURES}, got {arch!r}")
    if embedding_matrix is not None and embedding_matrix.shape != (vocab_size, embed_dim):
        raise ValueError(f"embedding matrix shape {embedding_matrix.shape} != "
                         f"({vocab_size}, {embed_dim})")

    init = (keras.initializers.Constant(embedding_matrix) if embedding_matrix is not None
            else "uniform")
    inp = keras.Input(shape=(max_len,), dtype="int32", name="token_ids")
    x = layers.Embedding(vocab_size, embed_dim, mask_zero=True, embeddings_initializer=init,
                         name="embedding")(inp)
    x = layers.SpatialDropout1D(spatial_dropout, name="spatial_dropout")(x)
    if arch == "lstm":
        x = layers.LSTM(hidden, name="lstm")(x)
    elif arch == "bilstm":
        x = layers.Bidirectional(layers.LSTM(hidden), name="bilstm")(x)
    else:
        seq = layers.Bidirectional(layers.LSTM(hidden, return_sequences=True), name="bilstm")(x)
        x, _ = AttentionPooling(attn_units, name="attention")(seq)
    x = layers.Dropout(dropout, name="dropout")(x)
    sentiment = layers.Dense(1, activation="sigmoid", name="sentiment")(x)
    rating = layers.Dense(1, activation="sigmoid", name="rating")(x)

    model = keras.Model(inp, {"sentiment": sentiment, "rating": rating}, name=arch)
    if not compile:  # inference only (the app); skips the optimizer
        return model
    model.compile(
        optimizer=keras.optimizers.Adam(lr, clipnorm=clipnorm),
        loss={"sentiment": "binary_crossentropy", "rating": "mse"},
        loss_weights={"sentiment": 1.0, "rating": rating_weight},
        metrics={"sentiment": ["accuracy"],
                 "rating": [keras.metrics.MeanAbsoluteError(name="mae")]},
    )
    return model


def attention_model(model: keras.Model) -> keras.Model:
    """token ids -> (P(positive), attention weights) for a bilstm_attention model."""
    layer = model.get_layer("attention")
    _, alpha = layer.output
    return keras.Model(model.input, [model.output["sentiment"], alpha])


def stars_to_target(rating: np.ndarray) -> np.ndarray:
    return ((np.asarray(rating, dtype=np.float32) - 1.0) / 9.0).reshape(-1, 1)


def target_to_stars(target: np.ndarray) -> np.ndarray:
    return 1.0 + 9.0 * np.asarray(target, dtype=np.float32).reshape(-1)


def load(path: str) -> keras.Model:
    return keras.models.load_model(path, custom_objects={"AttentionPooling": AttentionPooling})
