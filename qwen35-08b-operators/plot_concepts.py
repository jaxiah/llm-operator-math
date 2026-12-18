"""用手算样例生成概念图。此脚本只读源代码，不读取 checkpoint 或激活转储。"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
BLUE, TEAL, INK = "#285bb8", "#0c8574", "#21304d"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": INK, "text.color": INK,
    "figure.facecolor": "#f7faff", "savefig.dpi": 135,
})


def canvas(title, count=2, height=3.5):
    fig, axes = plt.subplots(1, count, figsize=(9.6, height), layout="constrained", squeeze=False)
    fig.suptitle(title, x=0.02, ha="left", fontweight="bold", fontsize=14)
    return fig, axes[0]


def matrix(ax, values, title, cols=None, rows=None, limit=None):
    values = np.asarray(values)
    limit = limit if limit is not None else max(float(np.abs(values).max()), 1)
    ax.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        color = "white" if abs(value) > 0.62 * limit else INK
        ax.text(j, i, f"{value:.3g}", color=color, ha="center", va="center", fontsize=10)
    ax.set_title(title)
    ax.set_xticks(range(values.shape[1]), cols if cols is not None else range(values.shape[1]))
    ax.set_yticks(range(values.shape[0]), rows if rows is not None else range(values.shape[0]))


def bars(ax, names, values, title, ylabel="Value"):
    ax.bar(names, values, color=[TEAL if value >= 0 else BLUE for value in values])
    ax.axhline(0, color=INK, linewidth=0.7)
    ax.set(title=title, ylabel=ylabel)


def plot_01():
    fig, (a, b) = canvas("An ID chooses a row; repeated IDs repeat the same feature vector")
    table = np.array([[1, 2], [0, -1], [3, 1]])
    ids = [2, 0, 2, 1]
    matrix(a, table, "Vocabulary rows E", ["feature 0", "feature 1"], ["ID 0", "ID 1", "ID 2"], limit=3)
    matrix(b, table[ids], "Rows in sequence order", ["feature 0", "feature 1"],
           [f"slot {i}: ID {idx}" for i, idx in enumerate(ids)], limit=3)
    return fig


def plot_02():
    fig, (a, b) = canvas("A linear output adds signed contributions from all input channels")
    contributions = np.array([[2, -2, -1], [4, 0, 0.5]])
    matrix(a, contributions, "Products x[i] × W[j,i]",
           ["x0", "x1", "x2"], ["out 0", "out 1"])
    b.bar(["out 0", "out 1"], contributions.sum(-1), color=BLUE, label="Sum of products")
    b.scatter(["out 0", "out 1"], contributions.sum(-1) + [0.5, -1], color=TEAL, s=65, label="After bias")
    b.axhline(0, color=INK, linewidth=0.7)
    b.set(title="Sum each row, then add its bias", ylabel="Output value")
    b.legend()
    return fig


def plot_03():
    fig, (a, b) = canvas("Centering subtracts a common component; RMS rescales the row")
    x = np.array([1.0, 3.0])
    centered = x - x.mean()
    for ax, vec, adjusted, title in (
        (a, x, x / np.sqrt(5), "RMSNorm preserves the direction"),
        (b, x, centered, "LayerNorm centers before rescaling"),
    ):
        for value, color, label in ((vec, BLUE, "Input (1,3)"), (adjusted, TEAL, "Before learned affine")):
            ax.quiver(0, 0, *value, angles="xy", scale_units="xy", scale=1, color=color, label=label)
        ax.set(aspect="equal", xlim=(-1.5, 3.5), ylim=(-1.5, 3.5), title=title,
               xlabel="Feature 0", ylabel="Feature 1")
        ax.axhline(0, color="#9baac0")
        ax.axvline(0, color="#9baac0")
        ax.legend(loc="lower right", fontsize=8)
    return fig


def plot_04():
    from math import erf

    fig, (a, b) = canvas("From a gate fraction to the value that passes through")
    x = np.linspace(-5, 5, 401)
    sigma = 1 / (1 + np.exp(-x))
    cdf = (1 + np.array([erf(t / np.sqrt(2)) for t in x])) / 2
    a.plot(x, sigma, label="Sigmoid", color=BLUE)
    a.plot(x, np.logaddexp(0, x), label="Softplus", color=TEAL)
    b.plot(x, x * sigma, label="SiLU", color=BLUE)
    b.plot(x, x * cdf, label="GELU (erf)", color=TEAL)
    b.plot(x, x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3))) / 2, "--", label="GELU (tanh)", color=INK)
    for ax in (a, b):
        ax.axvline(0, color="#a8b6cc")
        ax.axhline(0, color="#a8b6cc")
        ax.set(xlabel="Input x", ylabel="Output")
        ax.legend()
    return fig


def plot_silu_gate():
    fig, (a, b) = canvas("What changes when a smooth gate becomes sharper?")
    x = np.linspace(-4, 4, 450)
    for sharpness, color in ((0, "#a1aec3"), (1, BLUE), (4, TEAL)):
        gate = 1 / (1 + np.exp(-sharpness * x))
        label = f"κ = {sharpness:g}"
        a.plot(x, gate, color=color, label=label)
        b.plot(x, x * gate, color=color, label=label)
    a.set(title="The gate alone", xlabel="Input", ylabel="Passing fraction")
    b.plot(x, np.maximum(x, 0), "--", color=INK, label="ReLU limit")
    b.scatter([-1.2784645], [-0.2784645], color=BLUE, zorder=5)
    b.set(title="The input multiplied by its own gate", xlabel="Input", ylabel="Output")
    b.set_xlim(-2.4, 2.4)
    b.set_ylim(-1.3, 2.5)
    for ax in (a, b):
        ax.axhline(0, color="#cad3e4", linewidth=0.8)
        ax.axvline(0, color="#cad3e4", linewidth=0.8)
        ax.legend(loc="upper left")
    return fig


def plot_05():
    fig, (a, b) = canvas("Every output reads current and older values from one channel")
    x = np.array([1, 2, -1, 3, 2])
    taps = np.array([1, -1, 2, 1])
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, (3, 0)), 4)
    matrix(a, windows, "One row per time window",
           ["t−3", "t−2", "t−1", "t"], ["t=0", "t=1", "t=2", "t=3", "t=4"])
    bars(b, [str(t) for t in range(5)], windows @ taps, "After weighting by [1, −1, 2, 1]", "Pre-SiLU result")
    return fig


def plot_06():
    fig, (a, b) = canvas("One input controls the correction; another controls state retention")
    x = np.linspace(-5, 5, 240)
    a.plot(x, 1 / (1 + np.exp(-x)), color=BLUE, label="β = sigmoid(b)")
    for rate, color in [(0.5, "#78aaba"), (1, BLUE), (2, TEAL)]:
        b.plot(x, np.exp(-rate * np.logaddexp(0, x)), color=color, label=f"A = {rate:g}")
    a.set(title="How far to correct", xlabel="b", ylabel="β", ylim=(0, 1))
    b.set(title="How much of the old matrix remains", xlabel="a + dt_bias", ylabel="λ = exp(g)", ylim=(0, 1))
    for ax in (a, b):
        ax.axvline(0, linestyle=":", color=INK)
        ax.legend()
    return fig


def plot_07():
    fig, (a, b, c) = canvas("Delta rule · decay both rows, then correct the addressed row", 3, 3.45)
    matrices = [
        ([[0.5, 1.5], [-1, 2]], "Decayed state"),
        ([[1.25, 1.75], [0, 0]], "Outer product of key and correction"),
        ([[1.75, 3.25], [-1, 2]], "Updated state"),
    ]
    for ax, (values, title) in zip((a, b, c), matrices):
        matrix(ax, values, title, ["value 0", "value 1"], ["key A", "key B"], limit=3.25)
    return fig


def plot_08():
    fig, (a, b) = canvas("The readout is normalized first, then passed through a channel gate")
    x = np.array([3.0, 4.0])
    scale = x / np.sqrt((x*x).mean())
    weighted = scale * [2, 0.5]
    gate = np.array([1 / (1 + np.exp(-1)), -1 / (1 + np.exp(1))])
    matrix(a, [x, scale, weighted], "Shape stays at two value channels",
           ["channel 0", "channel 1"], ["readout", "unit RMS", "× weight"])
    matrix(b, [gate, weighted * gate], "The gate can reverse one channel",
           ["channel 0", "channel 1"], ["SiLU(z)", "final"])
    return fig


def plot_09():
    fig, (a, b) = canvas("RoPE rotates a plane and changes the phase of a dot product")
    phi = np.linspace(0, 2*np.pi, 240)
    a.plot(np.cos(phi), np.sin(phi), color="#adb9d1")
    a.quiver(0, 0, 1, 0, color=BLUE, angles="xy", scale_units="xy", scale=1, label="Original")
    a.quiver(0, 0, 0, 1, color=TEAL, angles="xy", scale_units="xy", scale=1, label="After 90°")
    a.set(aspect="equal", xlim=(-1.2, 1.2), ylim=(-1.2, 1.2),
          title="One pair of hidden channels", xlabel="First coordinate", ylabel="Second coordinate")
    a.legend(loc="lower right", fontsize=8)
    b.plot(np.degrees(phi), np.cos(phi), color=BLUE)
    b.scatter([0, 90, 180], [1, 0, -1], color=TEAL, zorder=3)
    b.set(title="Dot product of two unit vectors", xlabel="Relative phase (degrees)", ylabel="Dot product")
    return fig


def plot_10():
    fig, (a, b) = canvas("Softmax distributes one unit of probability across visible keys")
    scores = np.array([0, 1, 2])
    bars(a, ["0", "1", "2"], scores, "One query's logits", "Score")
    e = np.exp(scores - scores.max())
    p = e / e.sum()
    e_mask = np.exp(scores[:2] - scores[:2].max())
    keys = np.arange(3)
    b.bar(keys - 0.16, p, width=0.3, color=BLUE, label="All keys visible")
    b.bar(keys + 0.16, np.r_[e_mask/e_mask.sum(), 0], width=0.3, color=TEAL, label="Last key masked")
    b.set(title="Normalize over the real competitors", xlabel="Key index", ylabel="Probability", xticks=keys)
    b.legend()
    return fig


def plot_11():
    fig, (a, b) = canvas("Two query heads can share a key/value pair yet read different mixtures")
    scores = np.array([[0, np.log(3)], [np.log(3), 0]])
    e = np.exp(scores)
    p = e / e.sum(axis=-1, keepdims=True)
    matrix(a, p, "Different queries, same two keys", ["key 0", "key 1"], ["Q head 0", "Q head 1"], limit=1)
    raw = p @ [2, 6]
    matrix(b, [raw, raw * [0.5, 0.75]], "One output gate per head in this toy case",
           ["Q head 0", "Q head 1"], ["readout", "after gate"], limit=5)
    return fig


def plot_12():
    fig, (a, b) = canvas("SwiGLU combines independently projected values and gates")
    up = np.array([3, -2, 4])
    g = np.array([1.0, 0.0, -1.0])
    silu = g / (1 + np.exp(-g))
    matrix(a, [g, up, silu], "Two projections from the same input",
           ["hidden 0", "hidden 1", "hidden 2"], ["gate logits", "up vector", "SiLU(gate)"])
    bars(b, ["0", "1", "2"], silu * up, "Multiply corresponding channels", "Input to down projection")
    return fig


def plot_13():
    fig, (a, b) = canvas("Each residual addition keeps its own current starting point")
    x = np.array([2.0, -1.0])
    mix = np.array([1.0, 2.0])
    ff = np.array([-2.0, 1.0])
    h = x + mix
    for ax, vectors, title in [(a, [x, mix, h], "Mixer branch"), (b, [h, ff, h + ff], "MLP branch")]:
        ax.quiver(0, 0, *vectors[0], angles="xy", scale_units="xy", scale=1, color=BLUE, label="Incoming residual")
        ax.quiver(*vectors[0], *vectors[1], angles="xy", scale_units="xy", scale=1, color=TEAL, label="Branch update")
        ax.scatter(*vectors[2], color=INK, label="Sum")
        ax.set(aspect="equal", xlim=(-0.4, 3.5), ylim=(-1.4, 2.5), title=title, xlabel="Channel 0", ylabel="Channel 1")
        ax.legend(loc="upper left", fontsize=8)
    return fig


def plot_14():
    fig, (a, b) = canvas("The LM Head uses every embedding row as a scoring direction")
    rows = np.array([[1, 0], [0, 2], [-1, 1], [1, 1]])
    hidden = np.array([2, 1])
    matrix(a, rows, "One tied row per token", ["feature 0", "feature 1"], [f"ID {i}" for i in range(4)])
    bars(b, [f"ID {i}" for i in range(4)], rows @ hidden, "Scores for hidden vector (2,1)", "Logit")
    return fig


def plot_15():
    fig, (a, b) = canvas("A spatial patch becomes one short dot product per output channel")
    image = np.arange(1, 17).reshape(4, 4)
    matrix(a, image, "4 × 4 toy image with stride 2")
    a.axhline(1.5, color=INK, lw=2)
    a.axvline(1.5, color=INK, lw=2)
    matrix(b, [[1, 2, 5, 6], [3, 4, 7, 8], [9, 10, 13, 14], [11, 12, 15, 16]],
           "Flatten the pixels in each patch", ["top left", "top right", "bottom left", "bottom right"],
           ["patch 0", "patch 1", "patch 2", "patch 3"], limit=16)
    return fig


def plot_16():
    fig, (a, b) = canvas("Bilinear interpolation combines four position-table neighbors")
    matrix(a, [[0, 4], [8, 20]], "Neighbor values in one channel", ["x=0", "x=1"], ["y=0", "y=1"], limit=20)
    a.scatter(0.5, 0.25, s=70, marker="x", color=INK, label="Sample point")
    a.legend(loc="lower left", fontsize=8)
    matrix(b, [[0.375, 0.375], [0.125, 0.125]], "Weights at x=0.5, y=0.25",
           ["1−fx", "fx"], ["1−fy", "fy"], limit=0.4)
    return fig


def plot_17():
    fig, (a, b) = canvas("Vision attention is bidirectional inside each packed segment")
    allowed = np.zeros((5, 5))
    allowed[:3, :3] = 1
    allowed[3:, 3:] = 1
    matrix(a, allowed, "Two independent segments of lengths 3 and 2", limit=1)
    bars(b, ["patch 0", "patch 1", "patch 2", "patch 3", "patch 4"],
         [0.25, 0.25, 0.5, 0, 0], "Example weights for query patch 0", "Attention probability")
    return fig


def plot_18():
    fig, (a, b) = canvas("A Vision MLP expands one row, applies GELU, then mixes channels back")
    pre = np.array([1.5, 1.0, -1.0])
    inner = np.sqrt(2 / np.pi) * (pre + 0.044715 * pre**3)
    post = pre * (1 + np.tanh(inner)) / 2
    matrix(a, [pre, post], "Intermediate features of one patch",
           ["hidden 0", "hidden 1", "hidden 2"], ["after FC1", "after GELU"])
    bars(b, ["out 0", "out 1"], [post[0] + post[2], post[1] - post[2] + 0.25],
         "FC2 combines hidden channels", "Output value")
    return fig


def plot_19():
    fig, (a, b) = canvas("The spatial order of four patches becomes four channel slots")
    matrix(a, [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]], "Merged-friendly patch order", limit=15)
    a.axhline(1.5, color=INK, lw=2)
    a.axvline(1.5, color=INK, lw=2)
    matrix(b, [[1, -1], [-1, 1], [1, -1], [-1, 1]],
           "First block · four normalized pieces", ["feature 0", "feature 1"],
           ["top left", "top right", "bottom left", "bottom right"])
    return fig


def plot_20():
    fig, (a, b) = canvas("Replacing features leaves the physical slots in place")
    ids = np.arange(8)
    before = [[1, 0], [0, 1], [0, -1], [0, -1], [0, -1], [0, -1], [2, 0], [1, 1]]
    after = np.array(before)
    after[2:6] = [[2, 3], [2, 2], [3, 2], [3, 3]]
    matrix(a, after, "Features after filling slots 2–5", ["feature 0", "feature 1"], [f"slot {i}" for i in ids])
    for values, label, style in [
        ([0, 1, 2, 2, 2, 2, 4, 5], "T", "-"),
        ([0, 1, 2, 2, 3, 3, 4, 5], "H", "--"),
        ([0, 1, 2, 3, 2, 3, 4, 5], "W", ":"),
    ]:
        b.plot(ids, values, style, label=label, marker="o", ms=3)
    b.axvspan(1.5, 5.5, alpha=0.11, color=BLUE)
    b.set(title="Position axes in the same slots", xlabel="Physical slot", ylabel="Position ID", xticks=ids)
    b.legend()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operator", nargs="*", help="章节编号，省略则画全部")
    args = parser.parse_args()
    selected = args.operator or [f"{i:02d}" for i in range(1, 21)]
    for number in selected:
        folder, = ROOT.glob(f"{number}_*")
        fig = globals()[f"plot_{number}"]()
        fig.savefig(folder / "concept.png")
        plt.close(fig)
        if number == "04":
            fig = plot_silu_gate()
            fig.savefig(folder / "silu-gate.png")
            plt.close(fig)


if __name__ == "__main__":
    main()
