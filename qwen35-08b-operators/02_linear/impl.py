"""02 · Linear · 一个输出为什么等于一串有正有负的贡献。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

def linear(x, weight, bias=None):
    """沿输入特征轴求点积，保留 batch 和时间等前置轴。"""
    weighted_sum = x @ weight.T
    if bias is None:
        return weighted_sum
    return weighted_sum + bias


def check(d):
    return {"output": linear(d["x"], d["weight"], d.get("bias"))}


if __name__ == "__main__":
    from verify import main

    raise SystemExit(main(["02"]))
