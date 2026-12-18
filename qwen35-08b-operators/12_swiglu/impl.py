"""12 · SwiGLU · 候选特征和通行量为什么分两路算。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

from importlib import import_module

silu = import_module("04_activations.impl").silu
linear = import_module("02_linear.impl").linear


def swiglu(gate, up):
    gate_values = silu(gate)
    return gate_values * up


def feed_forward(x, gate_weight, up_weight, down_weight):
    gate = linear(x, gate_weight)
    up = linear(x, up_weight)
    hidden = swiglu(gate, up)
    return linear(hidden, down_weight)


def check(d):
    hidden = swiglu(d["gate"], d["up"])
    return {"hidden": hidden, "output": linear(hidden, d["down_rows"])}


if __name__ == "__main__":
    from verify import main

    raise SystemExit(main(["12"]))
