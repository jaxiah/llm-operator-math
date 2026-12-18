"""04 · Sigmoid、Softplus、SiLU 与 GELU · 一条曲线如何控制一个数。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

from math import erf, sqrt

import numpy as np


def sigmoid(x):
    log_denominator = np.logaddexp(0, -x)
    return np.exp(-log_denominator)


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.logaddexp(0, x)


def gelu(x):
    erf_values = np.vectorize(erf, otypes=[float])(x / sqrt(2))
    cdf = 0.5 * (1 + erf_values)
    return (x * cdf).astype(x.dtype)


def gelu_tanh(x):
    polynomial = x + 0.044715 * x**3
    approximate_cdf_twice = 1 + np.tanh(np.sqrt(2 / np.pi) * polynomial)
    return 0.5 * x * approximate_cdf_twice


def check(d):
    functions = {
        "sigmoid": sigmoid, "silu": silu, "softplus": softplus,
        "gelu": gelu, "gelu_tanh": gelu_tanh,
    }
    return {name: f(d[name]) for name, f in functions.items() if name in d}


if __name__ == "__main__":
    from verify import main

    raise SystemExit(main(["04"]))
