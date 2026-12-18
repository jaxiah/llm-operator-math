"""07 · Gated Delta Rule。先衰减状态，再写预测误差，用新状态读出。

纯 NumPy 实现。用 Qwen3.5-0.8B 的 prefill 与首步 decode 验证。
"""

from importlib import import_module

import numpy as np

gated_norm = import_module("08_gated_rmsnorm.impl").gated_rms_norm
linear = import_module("02_linear.impl").linear
causal_conv = import_module("05_causal_conv1d.impl").causal_conv
delta_gates = import_module("06_delta_gates.impl").delta_gates


def l2_normalize(x, eps=1e-6):
    squared_length = np.sum(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(squared_length + eps)


def gated_delta_step(state, q, k, v, g, beta):
    """更新一个位置。q 已归一化且缩放，k 已归一化；g 是对数保留率。"""
    # state [B,H,Dk,Dv]；retain [B,H,1,1]。
    retain = np.exp(g)[..., None, None]
    decayed = state * retain

    # key_col [B,H,Dk,1]；沿 key 轴加和，得到 [B,H,Dv]。
    key_col = k[..., :, None]
    predicted_value = np.sum(decayed * key_col, axis=-2)
    error = v - predicted_value
    correction = beta[..., None] * error

    # 外积 [B,H,Dk,1] × [B,H,1,Dv]，每头更新整张矩阵。
    updated = decayed + key_col * correction[..., None, :]
    query_col = q[..., :, None]
    readout = np.sum(updated * query_col, axis=-2)
    return readout, updated


def gated_delta_rule(q, k, v, g, beta, initial_state=None):
    """沿 T 依次走过 Q/K/V；返回所有 readout 和最后一份状态。"""
    batch, tokens, heads, key_dim = k.shape
    value_dim = v.shape[-1]
    q = l2_normalize(q) / np.sqrt(q.shape[-1])
    k = l2_normalize(k)
    if initial_state is None:
        state = np.zeros((batch, heads, key_dim, value_dim), dtype=v.dtype)
    else:
        state = initial_state.copy()
    output = np.empty_like(v)
    for t in range(tokens):
        output[:, t], state = gated_delta_step(
            state, q[:, t], k[:, t], v[:, t], g[:, t], beta[:, t],
        )
    return output, state


def delta_mixer(x, weights, history=None, initial_state=None):
    """0.8B 的完整 DeltaNet mixer，x 已经过 decoder 的输入 RMSNorm。"""
    shape = (*x.shape[:2], 16, 128)
    qkv = linear(x, weights["in_proj_qkv.weight"]).swapaxes(1, 2)
    kernel = weights["conv1d.weight"][:, 0]
    convolved = causal_conv(qkv, kernel, history).swapaxes(1, 2)
    q, k, v = (part.reshape(shape) for part in np.split(convolved, 3, axis=-1))
    a = linear(x, weights["in_proj_a.weight"])
    b = linear(x, weights["in_proj_b.weight"])
    beta, g = delta_gates(a, b, weights["A_log"], weights["dt_bias"])
    readout, state = gated_delta_rule(q, k, v, g, beta, initial_state)
    z = linear(x, weights["in_proj_z.weight"]).reshape(shape)
    gated = gated_norm(readout, z, weights["norm.weight"])
    projected = linear(gated.reshape(*x.shape[:2], -1), weights["out_proj.weight"])
    width = kernel.shape[-1]
    if history is None:
        history = np.zeros((*qkv.shape[:2], width), dtype=qkv.dtype)
    next_history = np.concatenate((history, qkv), axis=-1)[..., -width:]
    return projected, state, next_history


def check(d):
    output, state = gated_delta_rule(d["q"], d["k"], d["v"], d["g"], d["beta"], d.get("initial_state"))
    gated = gated_norm(output, d["z"], d["norm_weight"])
    projected = linear(gated.reshape(*gated.shape[:2], -1), d["out_rows"])
    return {"output": output, "state": state, "projected": projected}


if __name__ == "__main__":
    from verify import main

    raise SystemExit(main(["07"]))
