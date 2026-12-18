"""11 · 门控 GQA · 共享历史条目，每个查询仍独立取值。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

from importlib import import_module

import numpy as np

sigmoid = import_module("04_activations.impl").sigmoid
softmax = import_module("10_softmax.impl").softmax
linear = import_module("02_linear.impl").linear
rms_norm = import_module("03_normalization.impl").rms_norm
rotate = import_module("09_rotary_embedding.impl").rotate


def split_query_gate(projected, num_heads, head_dim):
    per_head = projected.reshape(*projected.shape[:-1], num_heads, 2 * head_dim)
    q, gate = np.split(per_head, 2, axis=-1)
    merged_gate = gate.reshape(*projected.shape[:-1], -1)
    return q, merged_gate


def attention(q, k, v, mask=None):
    """Q/K/V 为 [B,H,T,D]，返回 [B,T,H,D] 及各头权重。"""
    group = q.shape[1] // k.shape[1]
    k = np.repeat(k, group, axis=1)
    v = np.repeat(v, group, axis=1)
    scores = (q @ k.swapaxes(-1, -2)) / np.sqrt(q.shape[-1])
    if mask is not None:
        scores += mask
    weights = softmax(scores)
    context_by_head = weights @ v                  # [B,H,Tq,Dv]
    return context_by_head.swapaxes(1, 2), weights  # [B,Tq,H,Dv]


def gated_gqa(q, k, v, q_projected, mask=None):
    _, gate = split_query_gate(q_projected, q.shape[1], q.shape[-1])
    context, weights = attention(q, k, v, mask)
    merged = context.reshape(gate.shape)
    gated = merged * sigmoid(gate)
    return gated, weights


def full_mixer(x, weights, cos, sin, mask, previous_kv=None):
    """0.8B 的完整 GQA mixer，x 已经过 decoder 的输入 RMSNorm。"""
    projected = linear(x, weights["q_proj.weight"])
    q, _ = split_query_gate(projected, 8, 256)
    k = linear(x, weights["k_proj.weight"]).reshape(*x.shape[:2], 2, 256)
    v = linear(x, weights["v_proj.weight"]).reshape(*x.shape[:2], 2, 256).swapaxes(1, 2)
    q = rms_norm(q, weights["q_norm.weight"]).swapaxes(1, 2)
    k = rms_norm(k, weights["k_norm.weight"]).swapaxes(1, 2)
    q = rotate(q, cos[:, None], sin[:, None])
    k = rotate(k, cos[:, None], sin[:, None])
    if previous_kv is not None:
        old_k, old_v = previous_kv
        k = np.concatenate((old_k, k), axis=2)
        v = np.concatenate((old_v, v), axis=2)
    gated, _ = gated_gqa(q, k, v, projected, mask)
    return linear(gated, weights["o_proj.weight"]), (k, v)


def check(d):
    gated, weights = gated_gqa(d["q"], d["k"], d["v"], d["q_projected"], d.get("mask"))
    q_raw, _ = split_query_gate(d["q_projected"], d["q"].shape[1], d["q"].shape[-1])
    return {"output": gated, "weights": weights, "projected": linear(gated, d["out_rows"]), "q_raw": q_raw}


if __name__ == "__main__":
    from verify import main

    raise SystemExit(main(["11"]))
