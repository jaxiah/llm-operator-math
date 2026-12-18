"""19 · Patch Merger · 四个 patch 的位置怎样搬进一行向量。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

from importlib import import_module

gelu = import_module("04_activations.impl").gelu
linear = import_module("02_linear.impl").linear
layer_norm = import_module("03_normalization.impl").layer_norm


def merge_inputs(x, norm_weight, norm_bias, merge=2):
    normalized = layer_norm(x, norm_weight, norm_bias)
    combined_width = x.shape[-1] * merge**2
    return normalized.reshape(-1, combined_width)


def patch_merger(x, norm_weight, norm_bias, w1, b1, w2, b2):
    grouped = merge_inputs(x, norm_weight, norm_bias)
    preactivation = linear(grouped, w1, b1)
    hidden = gelu(preactivation)
    return linear(hidden, w2, b2)


def check(d):
    grouped = merge_inputs(d["x"], d["norm_weight"], d["norm_bias"])
    hidden = gelu(d["preactivation"])
    return {
        "grouped": grouped, "hidden": hidden,
        "output": linear(hidden, d["out_rows"], d["out_bias"]),
    }


if __name__ == "__main__":
    from verify import main

    raise SystemExit(main(["19"]))
