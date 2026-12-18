"""从激活值生成各章的示意图。另需 Matplotlib 和 Pillow。"""

from importlib import import_module
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from verify import ROOT


BLUE, GREEN, INK = "#245fe5", "#008477", "#1c2940"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "figure.facecolor": "#f8faff", "axes.facecolor": "#ffffff",
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 145,
})


def folder(number):
    directory, = ROOT.glob(f"{number:02d}_*")
    return directory


def load(number, case, name):
    return np.load(folder(number) / "reference" / case / f"{name}.npy", allow_pickle=False)


def panels(title, n=2, height=3.5):
    fig, axes = plt.subplots(1, n, figsize=(9.5, height), layout="constrained", squeeze=False)
    fig.suptitle(title, fontsize=15, fontweight="bold", x=0.02, ha="left")
    return fig, axes[0]


def save(fig, number):
    fig.savefig(folder(number) / "figure.png")
    plt.close(fig)


def heat(ax, data, title, xlabel, ylabel, *, limit=None, signed=True, bar=True):
    if signed:
        if limit is None:
            limit = max(float(np.percentile(np.abs(data), 98)), 1e-8)
        im = ax.imshow(data, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto", interpolation="nearest")
    else:
        im = ax.imshow(data, cmap="viridis", aspect="auto", interpolation="nearest", vmin=0, vmax=limit)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if bar:
        ax.figure.colorbar(im, ax=ax, shrink=0.82, pad=0.025)
    return im


def grid(ax, side, merge=1):
    for k in range(merge, side, merge):
        ax.axvline(k - 0.5, lw=0.7, color="#8290ab")
        ax.axhline(k - 0.5, lw=0.7, color="#8290ab")


def mark_image_tokens(ax, modality):
    idx = np.flatnonzero(modality == 1)
    ax.axvspan(idx[0] - 0.5, idx[-1] + 0.5, alpha=0.12, color=BLUE, label="Image slots")


def text_primitives():
    fig, (a, b) = panels("Token lookup: repeated IDs select identical rows")
    x = load(1, "prompt", "ref_output")[0]
    heat(a, x[:, :48], "Before image-token replacement", "Embedding channel", "Prompt token")
    a.axhspan(3.5, 19.5, facecolor="none", edgecolor=GREEN, lw=1)
    rows = load(1, "prompt", "rows")
    ids = load(1, "prompt", "row_ids")
    heat(b, rows[:, :48], "22 distinct vocabulary rows", "Embedding channel", "Selected row index")
    j = int(np.searchsorted(ids, 248056))
    b.axhline(j, c=GREEN, lw=1.5, label="Image placeholder row")
    b.legend(loc="upper left", fontsize=8)
    save(fig, 1)

    fig, (a, b) = panels("A linear output is the sum of signed channel contributions")
    x, w, y = (load(2, "delta_a", name) for name in ("x", "weight", "ref_output"))
    contributions = x[0, -1] * w[0]
    a.plot(contributions, color=BLUE, lw=0.7)
    a.axhline(0, color=INK, lw=0.6)
    a.set(title="Last prompt token · head 0", xlabel="Input channel", ylabel="x[i] × W[0,i]")
    b.plot(np.cumsum(contributions), color=GREEN, lw=1.2)
    b.axhline(y[0, -1, 0], ls="--", lw=1, color=INK, label="Reference result")
    b.set(title="Running sum over 1024 channels", xlabel="Channels included", ylabel="Partial sum")
    b.legend(fontsize=8)
    save(fig, 2)

    fig, (a, b) = panels("Normalization operates across the features of one row")
    for ax, case, index, title in (
        (a, "decoder_input", (0, -1), "Text token · RMSNorm"), (b, "vision", (0,), "Vision patch · LayerNorm")
    ):
        x, y = [load(3, case, key)[index] for key in ("x", "ref_output")]
        for values, label, color in ((x, "Input", BLUE), (y, "Output", GREEN)):
            ax.plot(np.linspace(0, 1, len(values)), np.sort(values), lw=1.4, label=label, color=color)
        ax.set(title=title, xlabel="Channel quantile", ylabel="Feature value", ylim=np.percentile(np.r_[x, y], [0.5, 99.5]))
        ax.legend(fontsize=8)
    save(fig, 3)

    fig, (a, b) = panels("Elementwise activations: gate strength and activation output")
    activations = import_module("04_activations.impl")
    x = np.linspace(-5, 5, 500)
    a.plot(x, activations.sigmoid(x), color=BLUE, label="Sigmoid")
    a.plot(x, activations.softplus(x), color=GREEN, label="Softplus")
    b.plot(x, activations.silu(x), color=BLUE, label="SiLU")
    b.plot(x, activations.gelu(x), color=GREEN, lw=2, label="GELU (erf)")
    b.plot(x, activations.gelu_tanh(x), color=INK, ls="--", lw=1, label="GELU (tanh)")
    for ax, title in ((a, "Controls in DeltaNet"), (b, "SiLU and GELU")):
        ax.axhline(0, color="#b5bfd2")
        ax.axvline(0, color="#b5bfd2")
        ax.set(title=title, xlabel="x", ylabel="f(x)")
        ax.legend(fontsize=8)
    save(fig, 4)


def delta_figures(modality):
    fig, (a, b) = panels("Causal convolution: four time taps for each Q/K/V channel")
    x, weight, y = (load(5, "prefill", name) for name in ("x", "weight", "ref_output"))
    channel = int(np.argmax(np.std(x[0, :128], axis=-1)))
    padded = np.pad(x[0, channel], (3, 0))
    contributions = np.lib.stride_tricks.sliding_window_view(padded, 4) * weight[channel]
    heat(a, contributions.T, f"Channel {channel} · input × tap", "Output token", "Time tap (old → new)")
    b.plot(contributions.sum(-1), color=BLUE, label="Sum of four taps")
    b.plot(y[0, channel], color=GREEN, label="After SiLU (reference)")
    mark_image_tokens(b, modality)
    b.set(title="One sum for every token", xlabel="Prompt token", ylabel="Channel value")
    b.legend(fontsize=8)
    save(fig, 5)

    fig, (a, b) = panels("DeltaNet controls vary by token and by head")
    heat(a, load(6, "prefill", "ref_beta")[0].T, "Correction fraction β", "Prompt token", "Head", limit=1, signed=False)
    g = load(6, "prefill", "ref_g")
    heat(b, np.exp(g[0]).T, "Retained fraction exp(g)", "Prompt token", "Head", limit=1, signed=False)
    for ax in (a, b):
        ax.axvline(3.5, color="#f3ca52", ls="--", lw=1)
        ax.axvline(19.5, color="#f3ca52", ls="--", lw=1)
    save(fig, 6)

    fig, (a, b, c) = panels("Decode update for one head: decay, then add an outer product", 3, 3.35)
    s0, s1, log_decay = (load(7, "decode", key) for key in ("initial_state", "ref_state", "g"))
    head = int(np.argmax(np.linalg.norm(s1[0] - s0[0], axis=(-1, -2))))
    decayed = s0[0, head] * np.exp(log_decay[0, 0, head])
    correction = s1[0, head] - decayed
    max_change_column = int(np.argmax(np.linalg.norm(correction, axis=0)))
    col = slice(max(0, min(max_change_column - 12, 104)), max(0, min(max_change_column - 12, 104)) + 24)
    max_change_row = int(np.argmax(np.linalg.norm(correction[:, col], axis=1)))
    start = max(0, min(max_change_row - 12, 104))
    row = slice(start, start + 24)
    zoom = (row, col)
    limit = max(np.percentile(np.abs(decayed[zoom]), 98), np.percentile(np.abs(correction[zoom]), 98))
    for ax, data, title in ((a, decayed, "Decayed memory"), (b, correction, "Rank-one correction"), (c, s1[0, head], "Updated memory")):
        heat(ax, data[zoom], title, f"Value channel (head {head})", "Key channel", limit=limit, bar=False)
    fig.colorbar(c.images[0], ax=[a, b, c], shrink=0.78, pad=0.018)
    save(fig, 7)

    fig, (a, b) = panels("Gated RMSNorm separates channel rescaling from input-dependent gating")
    normalize = import_module("03_normalization.impl").unit_rms
    silu = import_module("04_activations.impl").silu
    x, z, w, y = (load(8, "decode", key) for key in ("x", "z", "weight", "ref_output"))
    head = int(np.argmax(np.linalg.norm(y, axis=-1)))
    heat(a, np.stack([normalize(x)[head], (normalize(x) * w)[head], y[head]]),
         f"Head {head} · one readout", "Channel", "")
    a.set_yticks([0, 1, 2], ["Unit RMS", "× weight", "× SiLU(z)"])
    b.plot(z[head], color=BLUE, alpha=0.7, label="z")
    b.plot(silu(z[head]), color=GREEN, label="SiLU(z)")
    b.axhline(0, color=INK, lw=0.6)
    b.set(title="The output gate can change the sign", xlabel="Channel", ylabel="Gate value")
    b.legend(fontsize=8)
    save(fig, 8)


def text_attention(modality):
    fig, (a, b) = panels("Partial M-RoPE: rotate pairs from the first 64 channels")
    case = "prefill"
    q, ref = (load(9, case, key) for key in ("q", "ref_q"))
    positions = load(9, case, "positions")[:, 0]
    t, pair = 10, 1
    for vec, name, color in ((q[0, 0, t], "Before rotation", BLUE), (ref[0, 0, t], "After rotation", GREEN)):
        a.quiver(0, 0, vec[pair], vec[pair + 32], color=color, angles="xy", scale_units="xy", scale=1, label=name)
    radius = 1.23 * np.linalg.norm(q[0, 0, t, [pair, pair + 32]])
    a.set(xlim=(-radius, radius), ylim=(-radius, radius), aspect="equal", title=f"Image token {t} · Q head 0",
          xlabel="Channel 1", ylabel="Channel 33")
    a.axvline(0, color="#c2ccde")
    a.axhline(0, color="#c2ccde")
    a.legend(loc="lower right", fontsize=8)
    for row, label, style in zip(positions, ("T", "H", "W"), ("-", "--", ":")):
        b.plot(row, style, lw=1.7, label=label)
    mark_image_tokens(b, modality)
    b.set(title="The image region separates the three axes", xlabel="Prompt token", ylabel="Position ID")
    b.legend(fontsize=8)
    save(fig, 9)

    fig, (a, b) = panels("Softmax changes scores into a probability distribution over keys")
    scores, prob = (load(10, "prefill", key)[0, 0, 27] for key in ("scores", "ref_output"))
    keep = np.isfinite(scores) & (scores > -1e10)
    idx = np.arange(len(scores))
    a.bar(idx[keep], scores[keep], color=BLUE)
    b.bar(idx, prob, color=GREEN)
    for ax in (a, b):
        ax.axvspan(27.5, 40.5, color="#cbd3e3", alpha=0.55)
        ax.set(xlabel="Key token", xlim=(-0.6, 40.6))
    a.set(title="Head 0 · query token 27 (future shaded)", ylabel="Masked score")
    b.set(title=f"Probabilities sum to {prob.sum():.3f}", ylabel="Attention probability")
    save(fig, 10)

    fig, (a, b) = panels("Gated GQA: causal retrieval, then a gate on the retrieved features")
    heat(a, load(11, "prefill", "ref_weights")[0, 0], "Prefill attention · Q head 0", "Key token", "Query token", signed=False)
    proj, gate_out = (load(11, "prefill", key) for key in ("q_projected", "ref_output"))
    gating = import_module("11_gated_gqa.impl")
    sigmoid = import_module("04_activations.impl").sigmoid
    _, gate = gating.split_query_gate(proj, 8, 256)
    values = sigmoid(gate[0, -1, :48])
    b.plot(values, color=GREEN, label="Sigmoid gate")
    b.set(title="Last prompt token · first 48 channels", xlabel="Channel in Q head 0", ylabel="Gate multiplier", ylim=(0, 1.02))
    axis = b.twinx()
    nonzero = gate_out[0, -1, :48]
    axis.plot(nonzero / values, color=BLUE, ls=":", label="Context")
    axis.plot(nonzero, color=INK, lw=1, label="Gated context")
    axis.set_ylabel("Context value")
    axis.legend(loc="lower right", fontsize=8)
    b.legend(loc="upper left", fontsize=8)
    save(fig, 11)


def decoder_outputs(meta):
    fig, (a, b) = panels("SwiGLU multiplies two different projections channel by channel")
    silu = import_module("04_activations.impl").silu
    gate, up, out = (load(12, "layer0", key)[0, -1, :64] for key in ("gate", "up", "ref_hidden"))
    a.plot(silu(gate), color=BLUE, label="SiLU(gate)")
    a.plot(up, color=GREEN, label="up")
    a.legend(fontsize=8)
    a.set(title="Two branches at the last prompt token", xlabel="Intermediate channel", ylabel="Activation")
    b.bar(np.arange(len(out)), out, color=BLUE)
    b.set(title="Elementwise product", xlabel="Intermediate channel", ylabel="Input to down projection")
    save(fig, 12)

    fig, (a, b) = panels("Residual streams keep the original tensor and add branch results")
    signal, mixer, after, mlp, out = (load(13, "linear_layer", key)[0, -1, :24]
                                     for key in ("x", "mixer", "ref_after_mixer", "mlp", "ref_output"))
    limit = np.max(np.abs([signal, mixer, after, mlp, out]))
    for ax, series, titles in (
        (a, (signal, mixer, after), ("x", "DeltaNet branch", "After addition")),
        (b, (after, mlp, out), ("After mixer", "SwiGLU branch", "Layer output")),
    ):
        heat(ax, np.stack(series), "Last prompt token, layer 0", "Residual channel", "", limit=limit)
        ax.set_yticks([0, 1, 2], titles)
    save(fig, 13)

    fig, (a,) = panels("LM head: the highest full-vocabulary score selects the next token", 1, 3.5)
    ids, top, logits = (load(14, "prefill", key) for key in ("ids", "top_ids", "ref_logits"))
    top = top[:9][::-1]
    a.barh([f"ID {i}" + ("  ' blue'" if i == meta["generated_ids"][0] else "") for i in top],
           logits[0, -1, np.searchsorted(ids, top)],
           color=[GREEN if i == meta["generated_ids"][0] else BLUE for i in top])
    a.set(xlabel="Reference logit", title="Last prompt token · top 9 from all 248,320 vocabulary rows")
    save(fig, 14)


def vision_figures(image, modality):
    fig, (a, b) = panels("Patch embedding: 64 tubelets become 64 feature rows")
    a.imshow(image)
    for i in range(16, 128, 16):
        a.axhline(i - 0.5, c=INK, lw=0.65)
        a.axvline(i - 0.5, c=INK, lw=0.65)
    a.set(title="Input RGB image · each cell is 16×16", xlabel="Pixel x", ylabel="Pixel y")
    heat(b, load(15, "image", "ref_output")[:, :48], "Patch embeddings after Conv3d", "Output channel", "Patch index")
    save(fig, 15)

    fig, (a, b) = panels("Absolute position embeddings resample a learned 48×48 grid")
    ch = 7
    table = load(16, "image", "table")[:, ch].reshape(48, 48)
    coords = load(16, "image", "ref_coordinates")
    sampled = np.empty((8, 8))
    sampled[tuple(coords.T)] = load(16, "image", "ref_position")[:, ch]
    limit = float(np.percentile(np.abs(table), 99))
    heat(a, table, f"Learned grid · channel {ch}", "Learned column", "Learned row", limit=limit)
    points = np.linspace(0, 47, 8)
    xx, yy = np.meshgrid(points, points)
    a.scatter(xx, yy, s=7, c="#151f33", alpha=0.7)
    heat(b, sampled, "Bilinear samples added to patch features", "Image patch column", "Image patch row", limit=limit)
    save(fig, 16)

    fig, (a, b) = panels("Vision attention can read patches on both sides of the query")
    coords = load(16, "image", "ref_coordinates")
    values = np.empty((8, 8))
    target = int(np.flatnonzero(np.all(coords == (3, 3), axis=-1))[0])
    all_probs = load(17, "block0", "ref_weights")[0]
    head = int(np.argmin(np.sum(all_probs[:, target] ** 2, axis=-1)))
    probs = all_probs[head]
    heat(a, probs, f"Block 0 · head {head}", "Key patch index", "Query patch index", signed=False)
    values[tuple(coords.T)] = probs[target]
    heat(b, values, "One query mapped onto the image grid", "Patch column", "Patch row", signed=False)
    grid(b, 8, 2)
    b.scatter([3], [3], marker="x", s=60, c="white", label="Query (3, 3)")
    b.legend(fontsize=8)
    save(fig, 17)

    fig, (a, b) = panels("Vision MLP: GELU reshapes the activations of one patch")
    x, y = (load(18, "block0", key)[21] for key in ("preactivation", "ref_hidden"))
    a.scatter(x, y, s=5, alpha=0.25, color=BLUE)
    a.set(title="All 3072 channels of patch 21", xlabel="After first linear", ylabel="After tanh-GELU")
    b.hist(x, alpha=0.5, bins=42, color=BLUE, label="Before GELU")
    b.hist(y, alpha=0.55, bins=42, color=GREEN, label="After GELU")
    b.set(title="Activation distribution of the same patch", xlabel="Value", ylabel="Channels")
    b.legend(fontsize=8)
    save(fig, 18)

    fig, (a, b) = panels("Patch merger combines each spatial 2×2 block into one image token")
    coords = load(16, "image", "ref_coordinates")
    grouped = np.empty((8, 8))
    grouped[tuple(coords.T)] = np.arange(64) // 4
    a.imshow(grouped, cmap="tab20", vmin=0, vmax=19)
    for patch, (h, w) in enumerate(coords):
        a.text(w, h, str(patch), ha="center", va="center", fontsize=7,
               bbox={"fc": "white", "ec": "none", "alpha": 0.73, "pad": 0.9})
    grid(a, 8, 2)
    a.set(title="Labels are patch indices; color identifies a group", xlabel="Patch column", ylabel="Patch row")
    group = load(19, "image", "ref_grouped").reshape(16, 4, 768)
    heat(b, group[5, :, :64], "Merged token 5 · four concatenated pieces", "Channel within one patch", "Patch within the block")
    b.set_yticks(np.arange(4), ["Top left", "Top right", "Bottom left", "Bottom right"])
    save(fig, 19)

    fig, (a, b) = panels("Image-token injection replaces feature rows in the text stream")
    before, after = (load(20, "image_text", key)[0] for key in ("embeddings", "ref_embeddings"))
    limit = max(float(np.percentile(np.abs(before[:, :48]), 98)), 1e-8)
    heat(a, before[:, :48], "Token embedding lookup", "Embedding channel", "Prompt token", limit=limit)
    heat(b, after[:, :48], "Actual decoder input after replacement", "Embedding channel", "Prompt token", limit=limit)
    for ax in (a, b):
        lo, hi = np.flatnonzero(modality == 1)[[0, -1]]
        ax.axhspan(lo - 0.5, hi + 0.5, facecolor="none", edgecolor=GREEN, lw=1.4)
    save(fig, 20)


def main():
    meta = json.loads((ROOT / "run.json").read_text(encoding="utf-8"))
    modality = load(20, "image_text", "modality")[0]
    text_primitives()
    delta_figures(modality)
    text_attention(modality)
    decoder_outputs(meta)
    vision_figures(Image.open(ROOT / "sample.png"), modality)


if __name__ == "__main__":
    main()
