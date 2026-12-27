import argparse
import gc
import re
from pathlib import Path

import pandas as pd

from adfd import config as cfg
from adfd.models.base import build_detector

MARKER = "feature_extractor.conv_layers.0.conv.weight"
PARTS = ("feature_extractor.", "feature_projection.", "encoder.")
MODELS = ["aasist3", "spectra_aasist3", "ssl_aasist", "xlsr_mamba", "nes2net_v2"]
REFERENCES = ["facebook/wav2vec2-xls-r-300m", "facebook/wav2vec2-large-xlsr-53", "facebook/wav2vec2-large-lv60"]


def encoder_weights(state):
    prefixes = [key[: -len(MARKER)] for key in state if key.endswith(MARKER)]
    if len(prefixes) != 1:
        raise ValueError(f"expected one wav2vec2 encoder, found {len(prefixes)}")
    weights = {}
    for key, value in state.items():
        name = key[len(prefixes[0]):].replace("parametrizations.weight.original1", "weight_v")
        if not key.startswith(prefixes[0]) or not name.startswith(PARTS):
            continue
        if value.ndim >= 2 and name.endswith((".weight", ".weight_v")):
            weights[name] = value.detach().cpu()
    return weights


def group_of(name):
    layer = re.match(r"encoder\.layers\.(\d+)\.", name)
    return f"layer_{int(layer.group(1)):02d}" if layer else name.split(".")[0]


def compare(model, reference):
    totals = {}
    for name in sorted(set(model) & set(reference)):
        if model[name].shape != reference[name].shape:
            continue
        a, b = model[name].double().flatten(), reference[name].double().flatten()
        values = {"tensors": 1, "parameters": a.numel(), "dot": float(a @ b), "model_square": float(a @ a),
                  "reference_square": float(b @ b), "difference_square": float((a - b) @ (a - b))}
        for group in ("all", group_of(name)):
            total = totals.setdefault(group, dict.fromkeys(values, 0))
            for key, value in values.items():
                total[key] += value
    rows = []
    for group, total in totals.items():
        rows.append({
            "group": group,
            "tensors": total["tensors"],
            "parameters": total["parameters"],
            "cosine": total["dot"] / (total["model_square"] * total["reference_square"]) ** 0.5,
            "relative_distance": (total["difference_square"] / total["reference_square"]) ** 0.5,
        })
    return pd.DataFrame(rows)


def load_references(names, cache_dirs):
    from transformers import Wav2Vec2Model

    loaded = {}
    for name in names:
        for cache_dir in cache_dirs:
            try:
                model = Wav2Vec2Model.from_pretrained(name, cache_dir=cache_dir, local_files_only=True)
            except Exception as error:
                reason = " ".join(str(error).split())[:160]
                print(f"no weights of {name} in {cache_dir or 'the default cache'}: {type(error).__name__}: {reason}")
                continue
            loaded[name] = encoder_weights(model.state_dict())
            print(f"reference {name} from {cache_dir or 'the default cache'}")
            break
    return loaded


def cached_weights(repo):
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, "model.safetensors", local_files_only=True)).resolve()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--references", nargs="+", default=REFERENCES)
    parser.add_argument("--config", default="configs/models.yaml")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    settings = cfg.load_yaml(args.config)
    cache_dirs = [None] + sorted({entry["w2v_cache_dir"] for entry in settings.values() if entry.get("w2v_cache_dir")})
    references = load_references(args.references, cache_dirs)
    tables = []
    for name in args.models:
        try:
            detector = build_detector(name, sample_rate=16000, device="cpu", **settings[name])
            detector.load()
            weights = encoder_weights(detector.model.state_dict())
        except Exception as error:
            print(f"skip model {name}: {type(error).__name__}: {error}")
            continue
        for reference, reference_weights in references.items():
            table = compare(weights, reference_weights)
            table.insert(0, "reference", reference)
            table.insert(0, "model_name", detector.name)
            tables.append(table)
        del detector, weights
        gc.collect()
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(args.out, index=False)
    print(result[result["group"] == "all"].drop(columns="group").to_string(index=False))
    if "aasist3" in args.models:
        path = cached_weights(settings["aasist3"]["repo"])
        print(f"aasist3 weights: {path.name} {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
