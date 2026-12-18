"""10 · Softmax · 从互相竞争的分数变成一行读取权重。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

import numpy as np


def softmax(x):
    row_max = x.max(axis=-1, keepdims=True)
    shifted = x - row_max
    weights = np.exp(shifted)
    row_total = weights.sum(axis=-1, keepdims=True)
    return weights / row_total


def check(d):
    return {"output": softmax(d["scores"])}


if __name__ == "__main__":
    from verify import main

    raise SystemExit(main(["10"]))
