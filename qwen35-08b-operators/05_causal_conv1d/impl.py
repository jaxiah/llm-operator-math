"""05 · 因果 Depthwise Conv1d · 让每个 QKV 通道先读一个短窗口。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

from importlib import import_module

import numpy as np

silu = import_module("04_activations.impl").silu


def causal_conv(x, weight, history=None):
    """x 为 [B,C,T]，weight 为 [C,K]，历史按从旧到新排列。"""
    width = weight.shape[-1]
    if history is None:
        history = np.zeros((*x.shape[:2], width - 1), dtype=x.dtype)
    joined = np.concatenate((history, x), axis=-1)   # 拼时间轴，B 和 C 不变。
    output = np.empty_like(x)
    first = history.shape[-1] - width + 1
    for t in range(x.shape[-1]):
        start = first + t
        window = joined[..., start : start + width]  # [B,C,K]
        contributions = window * weight
        output[..., t] = np.sum(contributions, axis=-1)
    return silu(output)


def check(d):
    return {"output": causal_conv(d["x"], d["weight"], d.get("history"))}


if __name__ == "__main__":
    from verify import main

    raise SystemExit(main(["05"]))
