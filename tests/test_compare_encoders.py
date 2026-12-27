import importlib.util
import sys
import types

import pytest

torch = pytest.importorskip("torch")


def load_script():
    spec = importlib.util.spec_from_file_location("compare_encoders", "analysis/compare_encoders.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def encoder(seed, prefix="", position="encoder.pos_conv_embed.conv.weight_v"):
    generator = torch.Generator().manual_seed(seed)
    shapes = {
        "feature_extractor.conv_layers.0.conv.weight": (16, 1, 10),
        "feature_projection.projection.weight": (32, 16),
        position: (32, 2, 8),
        "encoder.layers.0.attention.k_proj.weight": (32, 32),
        "encoder.layers.11.feed_forward.output_dense.weight": (32, 64),
    }
    state = {prefix + name: torch.randn(shape, generator=generator) for name, shape in shapes.items()}
    state[prefix + "encoder.layers.0.layer_norm.weight"] = torch.ones(32)
    state["head.weight"] = torch.randn(4, 4)
    return state


def test_encoder_comparison_separates_descendants_from_unrelated_models():
    script = load_script()
    reference = script.encoder_weights(encoder(1))
    renamed = encoder(1, prefix="ssl.model.", position="encoder.pos_conv_embed.conv.parametrizations.weight.original1")
    tuned = script.encoder_weights({name: value + 0.05 * torch.randn(value.shape) for name, value in renamed.items()})
    unrelated = script.encoder_weights(encoder(2))

    assert set(tuned) == set(reference)
    assert "encoder.layers.0.layer_norm.weight" not in reference
    near = script.compare(tuned, reference).set_index("group")
    far = script.compare(unrelated, reference).set_index("group")
    assert set(near.index) == {"all", "feature_extractor", "feature_projection", "encoder", "layer_00", "layer_11"}
    assert near.loc["all", "tensors"] == 5
    assert near.loc["all", "cosine"] > 0.99
    assert near.loc["all", "relative_distance"] < 0.1
    assert abs(far.loc["all", "cosine"]) < 0.1


def test_encoder_comparison_rejects_models_without_the_encoder():
    with pytest.raises(ValueError):
        load_script().encoder_weights({"head.weight": torch.ones(2, 2)})


def test_references_are_searched_in_every_cache(monkeypatch):
    class Wav2Vec2Model:
        @staticmethod
        def from_pretrained(name, cache_dir, local_files_only):
            assert local_files_only
            if (name, cache_dir) not in {("first", None), ("second", "weights")}:
                raise OSError("not cached")
            return types.SimpleNamespace(state_dict=lambda: encoder(1))

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(Wav2Vec2Model=Wav2Vec2Model))
    loaded = load_script().load_references(["first", "second", "third"], [None, "weights"])
    assert set(loaded) == {"first", "second"}
    assert len(loaded["second"]) == 5
