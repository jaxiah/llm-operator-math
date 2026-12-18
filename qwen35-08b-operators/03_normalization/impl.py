"""03 · RMSNorm 与 LayerNorm · 为什么一行特征要先调整尺度。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

import numpy as np


def unit_rms(x, eps=1e-6):
    mean_square = (x * x).mean(axis=-1, keepdims=True)
    rms = np.sqrt(mean_square + eps)
    return x / rms


def rms_norm(x, weight, eps=1e-6):
    return unit_rms(x, eps) * (1 + weight)


def layer_norm(x, weight, bias, eps=1e-6):
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    return unit_rms(centered, eps) * weight + bias


def check(d):
    if "bias" in d:
        return {"output": layer_norm(d["x"], d["weight"], d["bias"])}
    return {"output": rms_norm(d["x"], d["weight"])}


if __name__ == "__main__":
    from verify import main

    raise SystemExit(main(["03"]))
