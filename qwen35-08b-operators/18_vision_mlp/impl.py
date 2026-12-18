"""18 · Vision MLP · 每行 patch 如何把读到的特征重新组合。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

from importlib import import_module

gelu_tanh = import_module("04_activations.impl").gelu_tanh
linear = import_module("02_linear.impl").linear


def vision_mlp(x, w1, b1, w2, b2):
    preactivation = linear(x, w1, b1)
    hidden = gelu_tanh(preactivation)
    return linear(hidden, w2, b2)


def check(d):
    hidden = gelu_tanh(d["preactivation"])
    return {"hidden": hidden, "output": linear(hidden, d["out_rows"], d["out_bias"])}


if __name__ == "__main__":
    from verify import main

    raise SystemExit(main(["18"]))
