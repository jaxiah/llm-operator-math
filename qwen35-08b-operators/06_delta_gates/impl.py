"""06 · DeltaNet 的两个状态门 · 旧记忆留多少，新误差写多少。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

from importlib import import_module

import numpy as np

activations = import_module("04_activations.impl")


def delta_gates(a, b, a_log, dt_bias):
    beta = activations.sigmoid(b)
    rate = np.exp(a_log)                        # [H]，每头的正速率。
    time_step = activations.softplus(a + dt_bias)  # [B,T,H]，每位置每头的正时间步。
    log_decay = -rate * time_step
    return beta, log_decay


def check(d):
    beta, g = delta_gates(d["a"], d["b"], d["a_log"], d["dt_bias"])
    return {"beta": beta, "g": g}


if __name__ == "__main__":
    from verify import main

    raise SystemExit(main(["06"]))
