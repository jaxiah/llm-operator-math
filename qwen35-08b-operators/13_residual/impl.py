"""13 · 残差连接 · 一个 block 怎样在原有表示上逐次修订。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

def residual(x, branch):
    """两条路径在同一位置、同一通道逐项相加。"""
    return x + branch


def check(d):
    after_mixer = residual(d["x"], d["mixer"])
    after_mlp = residual(after_mixer, d["mlp"])
    return {"after_mixer": after_mixer, "output": after_mlp}


if __name__ == "__main__":
    from verify import main

    raise SystemExit(main(["13"]))
