import numpy as np
import pytest

keras = pytest.importorskip("keras")
pytest.importorskip("tensorflow")

from imdb_lstm.models import (  # noqa: E402
    AttentionPooling,
    attention_model,
    build_model,
    load,
    stars_to_target,
    target_to_stars,
)

SMALL = dict(vocab_size=50, max_len=12, embed_dim=8, hidden=6, attn_units=4)


def batch(n=4, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.integers(2, 50, size=(n, SMALL["max_len"])).astype("int32")
    x[:, 8:] = 0                                            # post-padding
    return x


@pytest.mark.parametrize("arch", ["lstm", "bilstm", "bilstm_attention"])
def test_outputs_have_the_right_shape_and_range(arch):
    model = build_model(arch, **SMALL)
    out = model.predict(batch(), verbose=0)
    assert out["sentiment"].shape == (4, 1) and out["rating"].shape == (4, 1)
    assert np.all((out["sentiment"] >= 0) & (out["sentiment"] <= 1))


def test_attention_adds_the_cie3_weight_count():
    # With hidden 128 per direction (d = 256) and 64 attention units: 256*64 + 64 + 64.
    full = dict(vocab_size=1000, max_len=20, embed_dim=16, hidden=128, attn_units=64)
    gap = (build_model("bilstm_attention", **full).count_params()
           - build_model("bilstm", **full).count_params())
    assert gap == 16_512


def test_attention_ignores_padding_and_sums_to_one():
    model = build_model("bilstm_attention", **SMALL)
    _, alpha = attention_model(model).predict(batch(), verbose=0)
    assert np.allclose(alpha.sum(axis=1), 1.0, atol=1e-5)
    assert np.all(alpha[:, 8:] < 1e-6)


def test_padding_does_not_change_predictions():
    model = build_model("bilstm_attention", **SMALL)
    x = batch(1)
    y = x.copy()
    y[:, 8:] = 0                                            # same review, same padding
    a = model.predict(x, verbose=0)["sentiment"]
    b = model.predict(y, verbose=0)["sentiment"]
    assert np.allclose(a, b)


def test_pretrained_matrix_is_used():
    matrix = np.full((50, 8), 0.5, dtype="float32")
    model = build_model("lstm", embedding_matrix=matrix, **SMALL)
    assert np.allclose(model.get_layer("embedding").get_weights()[0], 0.5)
    with pytest.raises(ValueError):
        build_model("lstm", embedding_matrix=np.zeros((10, 8)), **SMALL)


def test_one_training_step_and_save_load(tmp_path):
    model = build_model("bilstm_attention", **SMALL)
    x = batch(8)
    y = {"sentiment": np.array([[0], [1]] * 4, "float32"),
         "rating": stars_to_target(np.array([1, 10] * 4))}
    model.fit(x, y, epochs=1, verbose=0)
    path = tmp_path / "m.keras"
    model.save(path)
    again = load(str(path))
    assert isinstance(again.get_layer("attention"), AttentionPooling)
    assert np.allclose(again.predict(x, verbose=0)["sentiment"],
                       model.predict(x, verbose=0)["sentiment"], atol=1e-6)


def test_star_scaling_round_trips():
    stars = np.array([1, 4, 7, 10])
    assert np.allclose(target_to_stars(stars_to_target(stars)), stars)


def test_unknown_architecture_is_rejected():
    with pytest.raises(ValueError):
        build_model("gru", **SMALL)
