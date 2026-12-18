"""15 · Conv3d Patch Embedding · 为什么一块像素可以变成一个视觉 token。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

from importlib import import_module

linear = import_module("02_linear.impl").linear


def patch_embedding(pixels, weight, bias):
    flat_kernel = weight.reshape(weight.shape[0], -1)
    pixels_per_patch = flat_kernel.shape[-1]
    flat_patches = pixels.reshape(-1, pixels_per_patch)
    return linear(flat_patches, flat_kernel, bias)


def check(d):
    return {"output": patch_embedding(d["pixels"], d["weight"], d["bias"])}


if __name__ == "__main__":
    from verify import main

    raise SystemExit(main(["15"]))
