"""17 · 视觉自注意力 · 一个 patch 怎样从同一张图读取别处。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

from importlib import import_module

import numpy as np

attend = import_module("11_gated_gqa.impl").attention
rotate = import_module("09_rotary_embedding.impl").rotate
linear = import_module("02_linear.impl").linear


def vision_attention(qkv, cos, sin, boundaries, heads):
    by_patch = qkv.reshape(len(qkv), 3, heads, -1)  # [N,3,H,D]
    q, k, v = by_patch.transpose(1, 0, 2, 3)       # 各 [N,H,D]
    q = rotate(q, cos[:, None], sin[:, None])
    k = rotate(k, cos[:, None], sin[:, None])
    segments = []
    probabilities = []
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        # 每个独立视觉段转成 attention 接收的 [1,H,T,D]。
        qkv_segment = [x[start:stop].transpose(1, 0, 2)[None] for x in (q, k, v)]
        context, weights = attend(*qkv_segment)
        segments.append(context.reshape(stop - start, -1))
        probabilities.append(weights)
    return np.concatenate(segments), probabilities


def check(d):
    context, weights = vision_attention(d["qkv"], d["cos"], d["sin"], d["boundaries"], int(d["heads"]))
    return {"context": context, "weights": weights[0], "output": linear(context, d["weight"], d["bias"])}


if __name__ == "__main__":
    from verify import main

    raise SystemExit(main(["17"]))
