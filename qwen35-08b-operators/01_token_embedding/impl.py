"""01 · Token Embedding · 让一个词表地址变成一行特征。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

import numpy as np


def token_embedding(ids, row_ids, rows):
    """row_ids 是已升序排列的词表行号，rows 仅包含本例访问的行。"""
    # 将原词表 ID 映射到这份紧凑参考表的行号。
    indices = np.searchsorted(row_ids, ids)
    if np.any(indices >= len(row_ids)) or np.any(row_ids[indices] != ids):
        raise ValueError("输入 ID 不在样本词表中")
    return rows[indices]


def check(d):
    return {"output": token_embedding(d["ids"], d["row_ids"], d["rows"])}


if __name__ == "__main__":
    from verify import main

    raise SystemExit(main(["01"]))
