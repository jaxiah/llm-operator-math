"""20 · 图文 token 注入 · 为什么视觉向量能进入同一条文本序列。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

from itertools import groupby

import numpy as np


def inject_image(embeddings, modality, image_features):
    output = embeddings.copy()
    image_slots = modality == 1
    output[image_slots] = image_features
    return output


def image_text_positions(modality, grid, merge=2):
    """无 padding 的图文样本，每个连续图像占位段消费一张图的网格。"""
    positions = np.empty((3, *modality.shape), dtype=np.int64)
    grids = iter(grid)
    for batch, types in enumerate(modality):
        position = 0
        for kind, group in groupby(enumerate(types), key=lambda pair: pair[1]):
            indices = [i for i, _ in group]
            if kind == 0:
                coords = np.broadcast_to(np.arange(len(indices)), (3, len(indices)))
            elif kind == 1:
                t, h, w = next(grids)
                coords = np.indices((t, h // merge, w // merge)).reshape(3, -1)
            else:
                raise ValueError(f"此图文实现不接受 modality={kind}")
            positions[:, batch, indices] = coords + position
            position += int(coords.max()) + 1
    next_position = positions.max(axis=(0, 2))[:, None] + 1
    physical_length = modality.shape[-1]
    delta = next_position - physical_length
    return positions, delta


def check(d):
    positions, delta = image_text_positions(d["modality"], d["grid"])
    return {
        "embeddings": inject_image(d["embeddings"], d["modality"], d["image_features"]),
        "positions": positions, "delta": delta,
    }


if __name__ == "__main__":
    from verify import main

    raise SystemExit(main(["20"]))
