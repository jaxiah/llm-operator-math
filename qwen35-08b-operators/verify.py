"""读取各算子旁的 .npy，只用 NumPy 重放并报告逐张量误差。"""

import argparse
from importlib import import_module
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
ATOL = 4e-5
RTOL = 4e-5


def compare(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError(f"形状不匹配，计算值 {actual.shape}，参考值 {expected.shape}")
    actual64, expected64 = actual.astype(np.float64), expected.astype(np.float64)
    diff = actual64 - expected64
    max_abs = float(np.max(np.abs(diff)))
    rms = float(np.sqrt(np.mean(diff * diff)))
    scale = float(np.sqrt(np.mean(expected64 * expected64)))
    relative_l2 = rms / scale if scale else (0.0 if rms == 0 else float("inf"))
    if np.issubdtype(expected.dtype, np.integer):
        passed = np.array_equal(actual, expected)
    else:
        passed = bool(
            np.isfinite(actual).all() and np.isfinite(expected).all()
            and np.allclose(actual, expected, atol=ATOL, rtol=RTOL)
        )
    return passed, max_abs, rms, relative_l2


def verify(selectors, show_results=False):
    rows = []
    for folder in sorted(ROOT.glob("[0-9][0-9]_*")):
        if selectors and not any(folder.name == s or folder.name.startswith(s + "_") for s in selectors):
            continue
        check = import_module(f"{folder.name}.impl").check
        cases = sorted((folder / "reference").iterdir())
        if not cases:
            raise ValueError(f"{folder.name} 缺少参考样本")
        for case in cases:
            data = {file.stem: np.load(file, allow_pickle=False) for file in sorted(case.glob("*.npy"))}
            expected = {key[4:]: value for key, value in data.items() if key.startswith("ref_")}
            actual = check({key: value for key, value in data.items() if not key.startswith("ref_")})
            if not expected or expected.keys() != actual.keys():
                raise ValueError(f"{case} 输出字段不匹配，计算 {sorted(actual)}，参考 {sorted(expected)}")
            for key, reference in expected.items():
                calculated = actual[key]
                passed, max_abs, rms, relative_l2 = compare(calculated, reference)
                shape = "×".join(map(str, reference.shape))
                rows.append((folder.name, case.name, key, shape, passed, max_abs, rms, relative_l2))
                if show_results:
                    label = f"{folder.name}/{case.name}/{key}"
                    show_result(label, calculated, reference, passed, max_abs, relative_l2)
    if not rows:
        raise ValueError("找不到所选算子")
    return rows


def show_result(label, actual, expected, passed, max_abs, relative_l2):
    absolute_error = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    mean_abs = float(absolute_error.mean())
    status = "PASS" if passed else "FAIL"
    print(
        f"{status} {label} shape={expected.shape} dtype={actual.dtype}/{expected.dtype} "
        f"maxabs={max_abs:.3e} meanabs={mean_abs:.3e} relL2={relative_l2:.3e}"
    )
    if not passed:
        # 非有限值优先显示，否则取最大绝对误差所在的下标。
        ranked = np.where(np.isfinite(absolute_error), absolute_error, np.inf)
        worst = np.unravel_index(ranked.argmax(), expected.shape)
        print(f"  worst index={worst} NumPy={actual[worst]} PyTorch={expected[worst]}")


def report(rows):
    cases = {(r[0], r[1]) for r in rows}
    count = sum(r[4] for r in rows)
    header = [
        "# NumPy 与 PyTorch 激活值对照", "",
        f"{len(cases)} 组样本，{count}/{len(rows)} 个输出张量通过。",
        f"逐元素判据为 |numpy - torch| ≤ {ATOL:g} + {RTOL:g} × |torch|，整数数组要求完全相等。",
        "相对 L2 为 ‖numpy − torch‖₂ / ‖torch‖₂。", "",
        "| 算子 / 用例 | 输出 | 形状 | 最大绝对误差 | RMSE | 相对 L2 | 结果 |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for name, case, key, shape, passed, max_abs, rms, relative in rows:
        header.append(
            f"| [{name}]({name}/README.md) / {case} | {key} | {shape} | "
            f"{max_abs:.3e} | {rms:.3e} | {relative:.3e} | {'通过' if passed else '失败'} |"
        )
    return "\n".join(header) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operator", nargs="*", help="算子编号（例如 07）或目录名，省略则运行全部")
    parser.add_argument("--report", action="store_true", help="更新根目录的验证报告")
    args = parser.parse_args(argv)
    if args.report and args.operator:
        parser.error("--report 需要运行全部算子")
    print(f"Float comparison: atol={ATOL:g}, rtol={RTOL:g}. Integer comparison: exact.")
    rows = verify(args.operator, show_results=True)
    passed = sum(r[4] for r in rows)
    print(f"{passed}/{len(rows)}")
    if args.report:
        (ROOT / "validation.md").write_text(report(rows), encoding="utf-8", newline="\n")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
