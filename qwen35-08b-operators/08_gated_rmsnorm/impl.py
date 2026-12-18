"""08 · Gated RMSNorm · 从记忆读出到残差流前还有一道门。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

from importlib import import_module

unit_rms = import_module("03_normalization.impl").unit_rms
silu = import_module("04_activations.impl").silu


def gated_rms_norm(x, z, weight, eps=1e-6):
    normalized = unit_rms(x, eps)
    scaled = normalized * weight
    gate = silu(z)
    return scaled * gate


def check(d):
    return {"output": gated_rms_norm(d["x"], d["z"], d["weight"])}


if __name__ == "__main__":
    from verify import main

    raise SystemExit(main(["08"]))
