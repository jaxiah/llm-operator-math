"""16 · 视觉绝对位置 · 从固定的学习表插值出任意图像网格。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

import numpy as np


def patch_coordinates(grid, merge=2):
    """一个宏块内先枚举 2×2，遍历完空间后才到下一时间片。"""
    return np.array([
        (h + dh, w + dw)
        for t, height, width in grid
        for _ in range(t)
        for h in range(0, height, merge)
        for w in range(0, width, merge)
        for dh in range(merge)
        for dw in range(merge)
    ])


def absolute_positions(table, grid, merge=2):
    side = int(np.sqrt(len(table)))
    result = []
    for t, height, width in grid:
        hw = patch_coordinates([(t, height, width)], merge)
        sampled_rows = np.linspace(0, side - 1, height)
        sampled_cols = np.linspace(0, side - 1, width)
        ys = sampled_rows[hw[:, 0]]
        xs = sampled_cols[hw[:, 1]]
        y0, x0 = ys.astype(int), xs.astype(int)
        y1, x1 = np.minimum(y0 + 1, side - 1), np.minimum(x0 + 1, side - 1)
        fy, fx = (ys - y0)[:, None], (xs - x0)[:, None]
        top = (1 - fx) * table[y0 * side + x0] + fx * table[y0 * side + x1]
        bottom = (1 - fx) * table[y1 * side + x0] + fx * table[y1 * side + x1]
        result.append((1 - fy) * top + fy * bottom)
    return np.concatenate(result)


def check(d):
    position = absolute_positions(d["table"], d["grid"])
    return {
        "position": position, "output": d["patch"] + position,
        "coordinates": patch_coordinates(d["grid"]),
    }


if __name__ == "__main__":
    from verify import main

    raise SystemExit(main(["16"]))
