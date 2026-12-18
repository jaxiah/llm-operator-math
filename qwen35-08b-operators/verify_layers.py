"""可选的整层重放，从 checkpoint 读取完整权重，用 NumPy 计算。"""

import argparse
from contextlib import ExitStack
from importlib import import_module
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

from verify import ROOT, compare, report


def load(folder, case, key):
    return np.load(ROOT / folder / "reference" / case / f"{key}.npy", allow_pickle=False)


def operator(folder):
    return import_module(f"{folder}.impl")


def run(path):
    weight_map = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    with ExitStack() as stack:
        shards = {}

        def weight(name):
            shard = weight_map[name]
            if shard not in shards:
                shards[shard] = stack.enter_context(safe_open(path / shard, framework="pt", device="cpu"))
            return shards[shard].get_tensor(name).float().numpy()

        def group(prefix):
            return {name.removeprefix(prefix): weight(name) for name in weight_map if name.startswith(prefix)}

        yield from replay(weight, group)


def replay(weight, group):
    rms = operator("03_normalization").rms_norm
    layer_norm = operator("03_normalization").layer_norm
    affine = operator("02_linear").linear
    residual = operator("13_residual").residual
    ff = operator("12_swiglu").feed_forward
    delta_mixer = operator("07_gated_delta_rule").delta_mixer
    full_mixer = operator("11_gated_gqa").full_mixer
    rope = operator("09_rotary_embedding")
    residuals = "13_residual"
    for index, layer_type, module_name in ((0, "linear", "linear_attn"), (3, "full", "self_attn")):
        prefix = f"model.language_model.layers.{index}."
        weights = group(prefix + module_name + ".")
        pre_weight = weight(prefix + "input_layernorm.weight")
        post_weight = weight(prefix + "post_attention_layernorm.weight")
        mlp_weights = tuple(weight(prefix + f"mlp.{name}_proj.weight") for name in ("gate", "up", "down"))
        state, history, kv = None, None, None
        for phase, suffix in (("prefill", "layer"), ("decode", "decode")):
            case = f"{layer_type}_{suffix}"
            x = load(residuals, case, "x")
            pre = rms(x, pre_weight)
            if index == 0:
                mixed, state, history = delta_mixer(pre, weights, history, state)
                yield residuals, case, "state", state, load("07_gated_delta_rule", phase, "ref_state")
                if phase == "prefill":
                    yield residuals, case, "conv_cache", history, load("05_causal_conv1d", "decode", "history")
            else:
                positions = load("09_rotary_embedding", phase, "positions")
                cos, sin = rope.text_frequencies(positions)
                mask = load("11_gated_gqa", phase, "mask")
                mixed, kv = full_mixer(pre, weights, cos, sin, mask, kv)
            h = residual(x, mixed)
            y = ff(rms(h, post_weight), *mlp_weights)
            yield residuals, case, "mixer", mixed, load(residuals, case, "mixer")
            yield residuals, case, "block", residual(h, y), load(residuals, case, "ref_output")

    vis_attention = operator("17_vision_attention").vision_attention
    vis_mlp = operator("18_vision_mlp").vision_mlp
    case = "vision_block"
    prefix = "model.visual.blocks.0."
    x = load("13_residual", case, "x")
    normalized = layer_norm(x, weight(prefix + "norm1.weight"), weight(prefix + "norm1.bias"))
    projected = affine(normalized, weight(prefix + "attn.qkv.weight"), weight(prefix + "attn.qkv.bias"))
    positions = load("09_rotary_embedding", "vision", "positions")
    cos, sin = operator("09_rotary_embedding").vision_frequencies(positions)
    boundaries = load("17_vision_attention", "block0", "boundaries")
    context, _ = vis_attention(projected, cos, sin, boundaries, 12)
    mixed = affine(context, weight(prefix + "attn.proj.weight"), weight(prefix + "attn.proj.bias"))
    h = residual(x, mixed)
    normalized = layer_norm(h, weight(prefix + "norm2.weight"), weight(prefix + "norm2.bias"))
    y = vis_mlp(normalized, weight(prefix + "mlp.linear_fc1.weight"), weight(prefix + "mlp.linear_fc1.bias"),
                weight(prefix + "mlp.linear_fc2.weight"), weight(prefix + "mlp.linear_fc2.bias"))
    yield "13_residual", case, "mixer", mixed, load("13_residual", case, "mixer")
    yield "13_residual", case, "block", residual(h, y), load("13_residual", case, "ref_output")

    merger = operator("19_patch_merger").patch_merger
    prefix = "model.visual.merger."
    keys = ("norm.weight", "norm.bias", "linear_fc1.weight", "linear_fc1.bias", "linear_fc2.weight", "linear_fc2.bias")
    y = merger(load("19_patch_merger", "image", "x"), *(weight(prefix + key) for key in keys))
    yield "19_patch_merger", "image", "merged", y, load("20_vision_token_injection", "image_text", "image_features")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    rows = []
    for folder, case, key, actual, expected in run(args.model):
        metrics = compare(actual, expected)
        rows.append((folder, case, key, "×".join(map(str, actual.shape)), *metrics))
        print(f"{'PASS' if metrics[0] else 'FAIL'} {folder}/{case}/{key} maxabs={metrics[1]:.3e}")
    if args.report:
        title = "# 整层重放对照（使用本地 checkpoint 的全部相关权重）"
        body = report(rows).replace("# NumPy 与 PyTorch 激活值对照", title, 1)
        (ROOT / "layer_validation.md").write_text(body, encoding="utf-8", newline="\n")
    return 0 if all(row[4] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
