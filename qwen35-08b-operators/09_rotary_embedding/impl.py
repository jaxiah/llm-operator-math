"""09 · 旋转位置编码 · 把距离变成 query 与 key 的相位差。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

import numpy as np


def text_frequencies(positions, dim=64, theta=10_000_000, sections=(11, 11, 10)):
    """positions 为 [3,B,T]，频率槽由 T/H/W 三个轴交错选取。"""
    slots = np.arange(dim // 2)
    axis = slots % 3
    axis = np.where(slots // 3 < np.asarray(sections)[axis], axis, 0)
    inv_freq = theta ** (-2 * slots / dim)
    per_slot_position = positions[axis].transpose(1, 2, 0)  # [B,T,slots]
    phase = per_slot_position * inv_freq
    phase = np.concatenate((phase, phase), axis=-1)
    return np.cos(phase), np.sin(phase)


def vision_frequencies(positions, dim=64, theta=10_000):
    """positions 为 [N,2]，角度先按 H、再按 W 排列。"""
    axis_width = dim // 2
    slots_per_axis = np.arange(axis_width // 2)
    inv_freq = theta ** (-2 * slots_per_axis / axis_width)
    axial_phase = positions[..., None] * inv_freq   # [N,2,slots_per_axis]
    phase = axial_phase.reshape(len(positions), -1)
    phase = np.concatenate((phase, phase), axis=-1)
    return np.cos(phase), np.sin(phase)


def rotate(x, cos, sin):
    """cos/sin 已广播到 x 的头维；尾部直接保留。"""
    width = cos.shape[-1]
    rotating = x[..., :width]
    lo, hi = np.split(rotating, 2, axis=-1)
    quarter_turn = np.concatenate((-hi, lo), axis=-1)
    result = rotating * cos + quarter_turn * sin
    return np.concatenate((result, x[..., width:]), axis=-1)


def check(d):
    vision = d["positions"].ndim == 2
    if vision:
        cos, sin = vision_frequencies(d["positions"], theta=float(d["theta"]))
        broadcast = (slice(None), None, slice(None))
    else:
        cos, sin = text_frequencies(d["positions"], theta=float(d["theta"]))
        broadcast = (slice(None), None, slice(None), slice(None))
    q = rotate(d["q"], cos[broadcast], sin[broadcast])
    k = rotate(d["k"], cos[broadcast], sin[broadcast])
    return {"cos": cos, "sin": sin, "q": q, "k": k}


if __name__ == "__main__":
    from verify import main

    raise SystemExit(main(["09"]))
