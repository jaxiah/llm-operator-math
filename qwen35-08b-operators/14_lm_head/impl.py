"""14 · LM Head · 最后一行如何给整个词表打分。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

from importlib import import_module

linear = import_module("02_linear.impl").linear


def lm_head(hidden, embedding_rows):
    # 此 checkpoint 把输入 embedding 与输出权重绑定到同一张表。
    return linear(hidden, embedding_rows)


def check(d):
    return {"logits": lm_head(d["hidden"], d["rows"])}


if __name__ == "__main__":
    from verify import main

    raise SystemExit(main(["14"]))
