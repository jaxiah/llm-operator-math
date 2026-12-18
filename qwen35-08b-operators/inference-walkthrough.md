# Qwen3.5-0.8B 推理导读 · 从视觉 block 到答案 token

[输入图像](sample.png)是一张白底蓝色方块图。我们问模型 “What color is the square? Answer in one word.” 这次模型生成的第一个 token 是 `6105`，解码为带前导空格的 ` blue`。追踪这个答案要走过两套 block。视觉编码器把像素变成可以交给语言模型的向量，语言模型再把图像与提问一起处理，直到最后一行能给词表打分。[本次运行记录](run.json)

## 1. 先看完整路径

![从图像、提问到首个答案 token](inference-diagrams/image-to-token.svg)

| 阶段 | 本例发生了什么 |
| --- | --- |
| 视觉编码 | `128×128` RGB 图像 → 64 个 `768` 维 patch → 12 层 ViT → 16 个 `1024` 维图像 token |
| 文本准备 | 聊天模板、问题和图像占位符 → 41 个 token ID → `[1,41,1024]` 词嵌入 |
| 图文融合 | 16 个图像向量填进第 4–19 行（从零计数）。每行还分配 T/H/W 位置 |
| LM prefill | 41 行一起通过 24 个文本 block。每层输出仍是 41 行，各层分别建立缓存 |
| LM decode | LM Head 用最后一行预测 ` blue`。把这个 token 和缓存送回同一个 LM，继续预测下一个 |

先沿这张图走两遍。第一遍跟一个 patch 穿过 ViT 的一个 block，再看 12 个 block 怎样传递整张图。第二遍让一行图文向量进入 LM，拆出文本 block 里的 GQA 和 DeltaNet，再追踪它们如何叠成 24 层。最后回到两套网络的接缝，看图像信息怎样跨过更多文本位置，进入缓存和答案。

下面的 PyTorch 风格示例取本地 checkpoint 已加载的模块和权重，按这次单图、单序列、无 padding 的 CPU FP32 推理展开。两处位置计算沿用 Transformers 的函数，注意力、DeltaNet 递推和缓存更新都在伪代码里显式写出。

## 2. ViT · 先从 64 个 patch 看一层，再看 12 层

### 2.1 图像怎样进入视觉编码器

处理器把一张 `128×128` 的图排成 `1×8×8` 的 T/H/W 网格。每个空间 patch 是 `16×16`。单图复制一帧，以适配 Conv3d 在时间维上的大小 2。处理器实际交给模型的是 `[64,1536]` 的像素块，其中 `1536 = 3×2×16×16`。Patch Embedding 用同一套卷积核将每个块投影到 768 维，得到 `[64,768]`。

这时每行来自固定位置的一小块像素。模型把学习到的 `48×48` 绝对位置表插值到这张图的 `8×8` 网格，再把相应向量加到每一行。进入 block 以后还有另一种位置信号。每个 block 对 Q、K 按 patch 行列做二维 RoPE，直接影响 patch 两两比较时的点积。绝对位置向量进入 residual stream，二维 RoPE 进入注意力的索引计算。[Patch Embedding](15_vision_patch_embed/README.md) · [绝对位置插值](16_vision_position/README.md) · [二维 RoPE](09_rotary_embedding/README.md)

### 2.2 拆开视觉 block 0

![视觉 block 的两条残差分支](inference-diagrams/vision-block.svg)

拿第 0 个视觉 block 举例。它要做的事可以分成两问。先问「这个 patch 要从其他哪几个 patch 取信息」，再问「拿到这些信息后，怎样重组自己这 768 个特征」。

第一问由多头自注意力回答。对输入 `x[p]`，LayerNorm 用的是**同一个 patch 的 768 个通道**，一次线性投影生成 Q、K、V。把每一路分成 12 个 64 维头，同一头里的一个 Q 与图像内 64 个 K 比较。比如第 21 行作为 query，一个头得到 64 个分数，softmax 后用这些权重读出 64 条 V 的加权和。做完所有 query，一个头的权重形状为 `[64,64]`，读出为 `[64,64]`。两者最后一轴的含义不同，前者数 key 位置，后者数 value 通道。这个单图段内的注意力是双向的，一个 patch 能看序列中放在它前面的 patch，也能看后面的 patch。拼回 12 个头并投影，得到 `[64,768]`，加回原来的 `x`。

第二问由 MLP 回答。先对相加后的 `h` 做另一个 LayerNorm，每行各自经过 `768→3072→GELU→768`。MLP 每次只处理所在 patch，那一行利用到的邻居信息已经由前一条注意力分支带进来了。第二次相加之后，64 行仍一一对应处在同样顺序的 64 个 patch。

```python
import torch
import torch.nn.functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf


def apply_rope(x, cos, sin):
    # cos/sin 已扩出 head 广播轴，最后一轴给出需要旋转的宽度。
    d = cos.shape[-1]
    a, b = x[..., :d].chunk(2, dim=-1)
    turn = torch.cat((-b, a), dim=-1)
    return torch.cat((x[..., :d] * cos + turn * sin, x[..., d:]), dim=-1)


def vision_block(block, x, cos, sin):
    P, D = x.shape                                   # 64, 768
    q, k, v = block.attn.qkv(block.norm1(x)).reshape(P, 3, 12, 64).unbind(1)
    q = apply_rope(q, cos[:, None, :], sin[:, None, :]).transpose(0, 1)
    k = apply_rope(k, cos[:, None, :], sin[:, None, :]).transpose(0, 1)
    v = v.transpose(0, 1)                           # 各 [12, 64, 64]

    scores = (q @ k.transpose(-1, -2)) * (64 ** -0.5)
    weights = scores.softmax(dim=-1)                 # [头, query patch, key patch]
    context = (weights @ v).transpose(0, 1).reshape(P, D)
    h = x + block.attn.proj(context)                  # 第一条 residual

    u = block.mlp.linear_fc1(block.norm2(h))          # [64, 3072]
    mlp = block.mlp.linear_fc2(F.gelu(u, approximate="tanh"))
    return h + mlp                                   # 第二条 residual
```

这段的计算结果可和 [视觉 block 0 的真实输入与输出](13_residual/reference/vision_block/) 对读。单独看注意力的话，[视觉注意力笔记](17_vision_attention/README.md)还保存了实际 QKV 投影、权重和拼头后的结果。

### 2.3 叠到 12 层，最后才合并 patch

Block 1 接到的是 block 0 更新后的整张 `[64,768]` 表。它用自己的权重重新生成 Q/K/V，读到的是前一层提取过的特征。越往后，每次 patch 间的信息交换都发生在新的特征空间。形状一直是 `[64,768]`，同一套 patch 坐标可以继续用于各层的二维 RoPE。到 block 11 结束，Patch Merger 才逐 patch 做 LayerNorm，再把每个已按 `2×2` 宏块排列的四行拼成一行。它先过 `3072→3072` 线性层和精确 GELU，再用 `3072→1024` 对齐 LM 的宽度。于是「64 个视觉 patch」和「16 个 LM 图像槽」之间有一个明确的变换边界。

```python
def vision_tower(visual, pixel_values, grid_thw):
    p = visual.patch_embed(pixel_values)             # [64, 768]
    indices, weights = hf.get_vision_interpolation_indices_and_weights(
        grid_thw, num_grid_per_side=48, mode="bilinear", align_corners=True,
        spatial_merge_size=2, kwargs={},
    )
    p = p + (visual.pos_embed(indices) * weights[..., None]).sum(dim=1)
    coords = hf.get_vision_position_ids(grid_thw, 2, kwargs={})
    cos, sin = visual.rotary_emb(p, coords)

    for block in visual.blocks:                      # 每层有自己的权重
        p = vision_block(block, p, cos, sin)         # 12 次 [64, 768] → [64, 768]

    merger = visual.merger
    grouped = merger.norm(p).reshape(-1, 4 * 768)    # [16, 3072]
    return merger.linear_fc2(F.gelu(merger.linear_fc1(grouped), approximate="none"))
```

这里图像向量的个数由网格和合并倍率决定，文本 decoder 的输入宽度由输出投影对齐。下一节先把 LM 当成一个接收 1024 维行的网络，随后再把这 16 行接进去。[视觉 MLP](18_vision_mlp/README.md) · [Patch Merger](19_patch_merger/README.md)

## 3. LM · 先拆一个 decoder block，再沿 24 层往上走

### 3.1 一个文本 block 有两次残差更新

![同一个文本 block 结构中，token mixer 可以是 DeltaNet 或 GQA](inference-diagrams/language-block.svg)

这次 prefill 的 LM 输入是 `[1,41,1024]`。和 ViT 一样，每个 block 先在位置之间交换信息，再逐位置重组通道。语言模型的约束是因果性。正在处理位置 $t$ 时，第一条分支只能用位置 $t$ 及其之前的内容。第 0 层将这条分支实现为 Gated DeltaNet，第 3 层实现为门控 GQA。两种分支的接口都把 1024 维向量变回 1024 维，后面共用同样的 block 结构。

这里的两处归一化都是按每行 1024 个通道计算的 RMSNorm。权重在 checkpoint 里用 $1+w$ 的形式作用到归一化结果上。第一条分支加回后，SwiGLU 对更新后的 `h` 做两次不同的 `1024→3584` 投影。一条是候选值 `up`，另一条经 SiLU 成为门，两者逐元素相乘。最后用 `3584→1024` 投影加回 `h`。所以文本里的 SwiGLU 和视觉 block 的 GELU MLP 都逐位置工作，前者在中间宽度上有两条相乘的分支。

```python
def rms_norm(norm, x):
    u = x.float()
    u = u * torch.rsqrt(u.square().mean(dim=-1, keepdim=True) + norm.eps)
    return (u * (1 + norm.weight.float())).to(x.dtype)


def decoder_block(block, x, cos, sin, cache):
    u = rms_norm(block.input_layernorm, x)
    if block.block_type == "linear_attention":
        mixed, cache = delta_mixer(block.linear_attn, u, cache)
    else:
        mixed, cache = gqa_mixer(block.self_attn, u, cos, sin, cache)
    h = x + mixed

    u = rms_norm(block.post_attention_layernorm, h)
    ff = block.mlp
    update = ff.down_proj(F.silu(ff.gate_proj(u)) * ff.up_proj(u))
    return h + update, cache
```

同一层的残差沿深度继续传到下一层。每个 mixer 还会写自己的缓存，留给**同一层的下一个时间步**。比如第 0 层生成的 DeltaNet 状态，到首步 decode 时回到第 0 层。下一层接到的是 block 的 `h + update`。这是整张图里两条不同的传递方向。[RMSNorm](03_normalization/README.md) · [SwiGLU](12_swiglu/README.md) · [残差连接](13_residual/README.md)

### 3.2 第 3 层的 mixer · GQA 随时可以查过去的 K/V

先看和 ViT 注意力接近的这一条。每个位置投影出 8 个 query 头，以及 2 个 key 头和 2 个 value 头，头宽 256。每四个 Q 头共享一套 K/V。`q_proj` 的 4096 个输出按头排列，每个头的一组 512 维里，前 256 给 query，后 256 给输出门。Q、K 再各自沿 256 维做 RMSNorm，按 T/H/W 位置旋转前 64 维。于是原来 ViT 的「64 个 patch 可以相互比较」变为「当前 query 与自己及之前的所有 key 比较」。

Prefill 的第 3 层，单头分数表为 `[41,41]`。假设 query 在索引 22，softmax 对前 23 列归一化，后 18 列被因果 mask 置为零。首步 decode 只产生一行新 Q，但该层保存了 41 条旧 K/V，再追加当前一条，分数表就变成 `[1,42]`。加权读出的 8 个头拼成 2048 维，乘 `sigmoid(输出门)` 后才用 `o_proj` 回到 1024 维。

```python
def gqa_mixer(attn, x, cos, sin, cache):
    B, T, _ = x.shape
    q, gate = attn.q_proj(x).reshape(B, T, 8, 512).chunk(2, dim=-1)
    k = attn.k_proj(x).reshape(B, T, 2, 256)
    v = attn.v_proj(x).reshape(B, T, 2, 256).transpose(1, 2)
    q = rms_norm(attn.q_norm, q).transpose(1, 2)
    k = rms_norm(attn.k_norm, k).transpose(1, 2)
    q = apply_rope(q, cos[:, None], sin[:, None])       # 只旋转前 64 维
    k = apply_rope(k, cos[:, None], sin[:, None])

    past = 0
    if cache is not None:
        old_k, old_v = cache
        past = old_k.size(2)
        k = torch.cat((old_k, k), dim=2)
        v = torch.cat((old_v, v), dim=2)
    cached_kv = (k, v)                                # 缓存仍然只有 2 个 KV 头

    keys = k.repeat_interleave(4, dim=1)               # 计算时与 8 个 Q 头对齐
    values = v.repeat_interleave(4, dim=1)
    scores = (q @ keys.transpose(-1, -2)) * (256 ** -0.5)
    query_slot = past + torch.arange(T, device=x.device)
    key_slot = torch.arange(k.size(2), device=x.device)
    scores = scores.masked_fill(key_slot[None, :] > query_slot[:, None], -torch.inf)
    context = scores.softmax(dim=-1) @ values
    readout = context.transpose(1, 2).reshape(B, T, 2048)
    output = attn.o_proj(readout * gate.reshape(B, T, 2048).sigmoid())
    return output, cached_kv
```

要分清代码里的两种索引。`query_slot` 和 `key_slot` 负责限定能看哪一列。`cos`、`sin` 中的 T/H/W 坐标负责改变 Q、K 怎么比较。到了图像段，这两种索引会走不同的序列。[门控 GQA](11_gated_gqa/README.md) · [部分 M-RoPE](09_rotary_embedding/README.md)

### 3.3 第 0 层的 mixer · DeltaNet 把过去折进一个可写的矩阵

![逐条访问 KV 和从递归状态读出](inference-diagrams/two-mixers.svg)

GQA 把每条 K/V 留下来，所以未来可以重新给每条记录打分。设想权重先用原始点积 $q^\top k_i$。当 Q、K、V 都写成列向量时，可以把过去的关联合到一张矩阵里。

$$
\sum_i(q^\top k_i)v_i
=\left(\sum_i k_i v_i^\top\right)^\top q
=S^\top q.
$$

这样读一个 query 时，可以直接拿 $S$ 做一次矩阵向量积。这个等式提供了理解递归记忆的入口，左边设置的是原始点积权重。GQA 用的是经过 softmax 的权重。DeltaNet 也进一步改变了上式右边的**写入规则**。如果每次只加 $kv^\top$，同一个 key 反复出现就会反复累加。假设该 key 原先读出 2、现在目标变成 0，直接加上 $k\cdot0$ 无法把原来的预测降下来。Delta rule 的做法是先用 key 看看已有的预测，再用「目标值减预测值」修正那一项关联。[Gated Delta Networks 论文](https://arxiv.org/abs/2412.06464)

在 Qwen3.5 的一个头里，第 $t$ 步先衰减旧状态，再写入修正，最后用当前 query 读更新后的状态。

$$
\begin{aligned}
\bar S_t &= \lambda_t S_{t-1} \\
e_t &= v_t-\bar S_t^\top k_t \\
S_t &= \bar S_t+\beta_t k_t e_t^\top \\
o_t &= S_t^\top \tilde q_t
\end{aligned}
$$

这里有两次读取。第一次用 $k_t$ 询问「写入之前，这张矩阵对当前 key 的预测是什么」。第二次用 $\tilde q_t$ 询问「写完以后，我该给当前 token 提供什么」。保留门 $\lambda_t$ 决定旧矩阵剩多少，校正门 $\beta_t$ 决定本次误差写多少。它们分别作用在整个旧矩阵和沿当前 key 方向的秩一更新上。若 $k_t$ 是单位向量，写完立即拿同一个 key 回读，结果就是旧预测与当前目标的插值。

#### 先手算三个 token

令 key 只有两个正交方向，$A=(1,0)$、$B=(0,1)$，value 暂时只有一维。矩阵 $S=(s_A,s_B)^\top$ 就能表示两条关联。前两步为便于手算取理想化的门值 1。

| 时间 | 当前 key → value | $\lambda$ | $\beta$ | 衰减后的 $S$ | 当前 key 的旧预测 → 目标 | 写完的 $S$ |
| --- | --- | ---: | ---: | --- | --- | --- |
| 1 | $A\to2$ | 1 | 1 | $(0,0)^\top$ | $0\to2$ | $(2,0)^\top$ |
| 2 | $B\to4$ | 1 | 1 | $(2,0)^\top$ | $0\to4$ | $(2,4)^\top$ |
| 3 | $A\to5$ | $1/2$ | $1/2$ | $(1,2)^\top$ | $1\to5$ | $(3,2)^\top$ |

第三步先把两条关联都减半。用 $A$ 回读得到 1，离目标 5 差 4。校正门是 $1/2$，沿 $A$ 只写 2，所以新状态变为 $(3,2)^\top$。这一步若 query 是 $A$ 就会读到 3，若是 $B$ 就会读到 2。真实的 key 之间会有方向重叠，因此更新一次关联也可能改变其他 key 的回读。

#### 回到 16 个真实头

![第 0 层 DeltaNet 的投影、递推、输出门和缓存](inference-diagrams/delta-update.svg)

真实 block 中，先将 1024 维输入投影到 6144 维 QKV 通道，做只看当前及前三步的逐通道因果卷积和 SiLU，然后拆成 Q、K、V，每路是 `[B,T,16,128]`。局部卷积让每个位置的 Q/K/V 已经带有短窗口信息。后面的矩阵递推接着处理更早的上下文，它有独立的状态，不能用这四步卷积历史代替。Q/K 逐头做 L2 归一化，Q 再除以 $\sqrt{128}$。

每个头的 $128×128$ 状态之外，还有三条来自当前 token 的控制。`a` 构造负的对数衰减 `g`，`exp(g)` 才是保留率。`b` 经 Sigmoid 得出校正门。还有 `z` 用于读出端的 Gated RMSNorm，改变送回 residual 的通道。下面的 `for t` 特意保留，展示 prefill 和 decode 共用的数学顺序。

```python
def delta_mixer(attn, x, cache):
    B, T, _ = x.shape
    qkv = attn.in_proj_qkv(x).transpose(1, 2)          # [B, 6144, T]
    if cache is None:
        old_conv = qkv.new_zeros(B, 6144, 4)
        state = qkv.new_zeros(B, 16, 128, 128)        # [B, head, key_dim, value_dim]
    else:
        old_conv, state = cache

    stream = torch.cat((old_conv, qkv), dim=-1)
    convolved = F.conv1d(stream, attn.conv1d.weight, groups=6144)[..., -T:]
    q, k, v = (
        part.reshape(B, T, 16, 128)
        for part in F.silu(convolved).transpose(1, 2).chunk(3, dim=-1)
    )
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) / (128 ** 0.5)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    beta = attn.in_proj_b(x).sigmoid()                # [B, T, 16]
    g = -attn.A_log.float().exp() * F.softplus(attn.in_proj_a(x).float() + attn.dt_bias)
    z = attn.in_proj_z(x).reshape(B, T, 16, 128)

    readouts = []
    for t in range(T):
        state = state * g[:, t, :, None, None].exp()
        key = k[:, t, :, :, None]                    # [B, head, key_dim, 1]
        predicted = (state * key).sum(dim=-2)
        correction = (v[:, t] - predicted) * beta[:, t, :, None]
        state = state + key * correction.unsqueeze(-2)
        readouts.append((state * q[:, t, :, :, None]).sum(dim=-2))
    o = torch.stack(readouts, dim=1)                 # [B, T, 16, 128]

    unit = o * torch.rsqrt(o.square().mean(-1, keepdim=True) + attn.norm.variance_epsilon)
    gated = unit * attn.norm.weight * F.silu(z)
    return attn.out_proj(gated.reshape(B, T, 2048)), (stream[..., -4:], state)
```

实跑首步 decode 的第 0 层、头 13，旧矩阵先乘约 `0.183`，写入系数约为 `0.655`。这两个数来自把 ` blue` 送入该层时的实际参数。第 7 章的热力图就是这一头衰减、写入和相加的状态切片。[因果卷积](05_causal_conv1d/README.md) · [两个状态门](06_delta_gates/README.md) · [Gated Delta Rule](07_gated_delta_rule/README.md) · [Gated RMSNorm](08_gated_rmsnorm/README.md)

### 3.4 叠到 24 层，为什么缓存按层分开

第 0、1、2 层各自对整条序列做一次有状态的混合，每层产生新的 `[B,T,1024]`。第 3 层拿到这些更新过的行，才用该层的权重投影出供逐位置检索的 K/V。此后四层一组重复 6 次。每经过一个 block，序列的位置和宽度都保持，位置上的表示会变。全注意力层从自己的输入生成缓存，DeltaNet 层也只读写自己那份卷积历史和状态。最后一层输出再经过全局的 final RMSNorm。

```python
def run_lm(lm, x, thw_positions, layer_caches):
    cos, sin = lm.rotary_emb(x, thw_positions)        # [B, T, 64]
    next_caches = []
    for block, cache in zip(lm.layers, layer_caches): # 0–23
        x, next_cache = decoder_block(block, x, cos, sin, cache)
        next_caches.append(next_cache)
    return rms_norm(lm.norm, x), next_caches
```

沿深度往下看，是把同一长度的特征表变换 24 次。沿时间看，同一个第 0 层从前一个 token 继承矩阵，同一个第 3 层从前一个 token 继承 K/V。固定头数和头宽时，DeltaNet 每增加一个 token 就多一次同样大小的状态更新。GQA 在 prefill 中概念上比较 $1+2+\cdots+T$ 对位置，在生成时保留逐个检索旧位置的能力。于是同一个 LM 既能沿深度传递由固定形状状态混合出的特征，也会定期直接访问各个历史槽。实际 Transformers 可以用分块算法计算 DeltaNet 的 prefill，本节伪代码用逐步更新来把计算顺序写出来。[Qwen3.5-0.8B 模型卡](https://huggingface.co/Qwen/Qwen3.5-0.8B) · [Transformers Qwen3.5 文档](https://huggingface.co/docs/transformers/model_doc/qwen3_5)

## 4. ViT 和 LM 怎样深入到同一条序列

### 4.1 先接特征宽度，再接 token 数和位置

处理器根据图像网格与空间合并倍率算出需要 16 个占位符，视觉编码器最终输出的也正好是 16 行。Patch Merger 的最后一个投影将它们变成 LM 接受的 1024 维。占位符在词表里有 ID，但在启动文本 block 之前，实际送入这些位置的是 ViT 写出来的向量。代码中的布尔索引替换和 Transformers 的 `masked_scatter` 在这条样本上表达相同的逐行替换。

```python
def prepare_prefill(root, batch):
    lm = root.language_model
    ids = batch.input_ids                            # [1, 41]
    image_rows = vision_tower(root.visual, batch.pixel_values, batch.image_grid_thw)
    x = lm.embed_tokens(ids)
    image_slots = ids == root.config.image_token_id
    assert image_rows.shape == (int(image_slots.sum()), x.shape[-1])
    x[image_slots] = image_rows.to(x.dtype)          # 第 4–19 行

    thw, delta = root.get_rope_index(
        ids, batch.mm_token_type_ids,
        image_grid_thw=batch.image_grid_thw, attention_mask=batch.attention_mask,
    )
    return x, thw, delta                             # [1,41,1024], [3,1,41], [1,1]
```

用两个具体位置区分不同的空间尺度。本例图像的第一个视觉 token 来自 ViT 网格的左上 `2×2` 个 patch，进入 LM 的物理槽 4，三轴位置是 $(4,4,4)$。最后一个视觉 token 进入物理槽 19，三轴位置是 $(4,7,7)$。后面的 `<|vision_end|>` 已到物理槽 20，三轴位置从 $(8,8,8)$ 继续。ViT 用的是合并前 `8×8` 的 patch 坐标，LM 用的是合并后 `4×4` 的视觉 token 坐标，并把它们排到文字前后的位置体系里。实际张量仍有 41 行，图像内容也确实占了 16 行。

### 4.2 从图像槽进入后续文字的两条路径

![图像经一次向量注入后，如何进入同一序列内的多层混合](inference-diagrams/vision-language-fusion.svg)

以问题中的 ` color` 为例，它在索引 22。图像槽 4–19 排在它之前，所以从 LM 第 0 层开始，图像信息就能进入这个文字位置。可以沿两种 mixer 逐层跟踪。

1. **第 0–2 层的 DeltaNet。** 同一个层的 QKV 投影与门在所有位置工作，包含图像位置和文字位置。图像槽经过该层时，用它们生成的 K、V 写入矩阵状态。等第 22 个索引的文字位置到来，它的 Q 读的是已经经过那些图像槽与中间位置更新的矩阵。由于第 0 层的输出进入第 1 层，后面层的图像槽和文字槽会分别生成它们自己的 K、V 和门，融合可以沿深度继续。
2. **第 3 层的 GQA。** 到这一层时，图像槽已经是前面三个文本 block 变换过的表示。第 3 层给这些槽分别建立 K/V，` color` 位置生成的 Q 可以直接给它们打分。实际 activation dump 中，第 3 层头 0 在 ` color` 这个 query 上，16 个图像 key 得到了约 **76.4%** 的 softmax 权重。这个数字描述该头的权重分配，后面还要用 V 计算加权和，再经过输出门、其他头与后续层。[第 3 层实际权重](11_gated_gqa/reference/prefill/ref_weights.npy)
3. **继续向上，直到结束位置。** 每层的 residual stream 都同时容纳图像槽和文字槽。较晚的文字行可通过之前已经混入图像信息的文字行取得上下文，也可以在全注意力层直接读图像槽。由于 decoder 是因果的，本例的图像槽先于问题，图像槽自身在 LM 内只能读取截至各自位置的上下文。ViT 阶段已经允许同一张图的 patch 双向交互。

这里的接口是 **ViT 完成一次图像编码，图像特征在 LM 入口写入一次，之后由 LM 的各层在同一个序列里反复混合**。所以缓存里留的是各个文本层处理图文之后形成的状态或 K/V。你在第 3 层看到的图像 K/V，是该层从此时的 residual 行生成的，并由该层自己保存。[图像槽替换与三轴位置](20_vision_token_injection/README.md) · [两类层的缓存实测](layer_validation.md)

### 4.3 一次只改颜色的实际对照

为了看看图像这条路是否真的改变了最终预测，我用同一 checkpoint、同一句问题、同一个模板和同样的方块位置再跑两次。两次的 41 个输入 ID 完全一致，改动只有 RGB 方块填充色。取 prefill 在全词表打分后的第一名。

| 方块填充色 | 首个 token ID | 解码 | 该 token 的 logit |
| --- | ---: | --- | ---: |
| 蓝色 `#165dff` | 6105 | ` blue` | 20.387 |
| 红色 `#ff1616` | 2438 | ` red` | 21.559 |

图像改动从像素传到 ViT，再从替换掉的 16 行传到文本 stack，最后一行的词表首选随之改变。这个对照观察的是首 token。蓝色样本还有下面的缓存 decode 记录。

## 5. Prefill 和 decode 怎样走同一套 block

![首个生成 token 与缓存如何进入下一轮](inference-diagrams/prefill-and-decode.svg)

**Prefill** 从 41 行图文输入和空缓存开始跑 `run_lm`。每个 DeltaNet 层按时间把这 41 行混入矩阵，同时为每行读出一个结果。每个 GQA 层对所有可见位置计算有因果 mask 的注意力，也为每行读出一个结果。沿深度走完 24 层后，最终归一化输出的最后一行对应 prompt 末尾。LM Head 用共享词嵌入权重给 248,320 个词表项评分，选出 ID 6105。现在图文的 41 个位置已进入文本层缓存，而 ID 6105 是刚选出的下一位置。

**首步 decode** 把 ID 6105 查表成 `[1,1,1024]`，和 prefill 缓存送入同一套 24 层。物理序列索引是 41，即第 42 个位置。M-RoPE 用的是 $(29,29,29)$，因为 prefill 算出了 $-12$ 的位置偏移，来自 16 个视觉槽只推进 4 个坐标。生成阶段只输入新的文本 token，prefill 缓存让它继续取得图文上下文。

| 缓存 | 刚完成 41-token prefill | 把 ` blue` 送回并处理之后 |
| --- | --- | --- |
| 第 0 层 DeltaNet 矩阵 | `[1,16,128,128]` | 同样形状，每头更新一次 |
| 第 0 层 DeltaNet 卷积历史 | `[1,6144,4]` | 同样形状，滑窗向前一格 |
| 第 3 层 GQA 的 K、V（各一份） | `[1,2,41,256]` | `[1,2,42,256]` |

下面把前面定义的 `prepare_prefill` 和 `run_lm` 接成最外层的生成循环。代码中 `past_slots` 用来计算下一个 token 的位置。真正的各层状态和 K/V 仍分别留在 `caches` 里。

```python
def generate_sample(model, batch, max_new_tokens=16):
    root = model.model
    lm = root.language_model
    x, thw, rope_delta = prepare_prefill(root, batch)
    hidden, caches = run_lm(lm, x, thw, [None] * len(lm.layers))
    past_slots = x.shape[1]

    eos = model.generation_config.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos or [])
    ids = []
    for step in range(max_new_tokens):
        logits = model.lm_head(hidden[:, -1, :])
        next_id = logits.argmax(dim=-1, keepdim=True)  # [1, 1]
        ids.append(next_id.item())
        if ids[-1] in stop_ids or step + 1 == max_new_tokens:
            break

        x = lm.embed_tokens(next_id)                  # [1, 1, 1024]
        thw = (past_slots + rope_delta).unsqueeze(0).expand(3, -1, -1)
        hidden, caches = run_lm(lm, x, thw, caches)
        past_slots += 1
    return ids
```

第一次循环顶部的 `hidden` 来自 prefill，预测 ` blue`。它被送回去之后，下一轮才用这个新位置的 `hidden` 预测后续 token。实跑生成 ID 为 `[6105,248046,198,248044]`，跳过特殊标记后得到 ` blue\n`。这条固定序列也让我们能清楚对照首个答案 token 前后，模型在不同层保留了哪些图文信息。[本次推理数据](run.json) · [实际采集脚本](dump_activations.py) · [LM Head 的参考 logits](14_lm_head/README.md)

### 5.1 把前面的代码连起来运行

按文中顺序定义各个函数，在笔记目录下用下面这段加载这次采集的 checkpoint 和输入。

```python
import json
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor, AutoModelForMultimodalLM

torch.set_num_threads(8)
run = json.loads(Path("run.json").read_text(encoding="utf-8"))
processor = AutoProcessor.from_pretrained(run["model"], local_files_only=True)
model = AutoModelForMultimodalLM.from_pretrained(
    run["model"], local_files_only=True, dtype=torch.float32, attn_implementation="eager",
).eval()
with Image.open("sample.png") as image:
    batch = processor(
        images=image.convert("RGB"), text=run["prompt"], do_resize=False, return_tensors="pt",
    )
with torch.inference_mode():
    ids = generate_sample(model, batch)
print(ids)
print(repr(processor.tokenizer.decode(ids, skip_special_tokens=True)))
```

把导读中的代码段连起来实际运行后，将结果与原 Transformers 模型逐项对照。16 个 merger 输出向量完全相同，prefill 和首步 decode 的全词表 logits 最大绝对误差分别是 `2.91e-5` 和 `3.10e-5`。生成的 4 个 ID 一致。这组结果来自导读的 PyTorch 实现，原来的逐算子验证报告记录的是 NumPy 对照。

## 6. 沿哪一层继续往下看

| 想从整体细化到哪一步 | 对应算子与验证 |
| --- | --- |
| 视觉 block 怎样把空间信息带进一个 patch | [17 · 视觉注意力](17_vision_attention/README.md) → [18 · 视觉 MLP](18_vision_mlp/README.md) → [13 · 残差](13_residual/README.md) |
| 视觉 tower 怎样把 64 行变成 16 个 LM 图像槽 | [15 · Patch Embedding](15_vision_patch_embed/README.md) → [16 · 绝对位置插值](16_vision_position/README.md) → [19 · Patch Merger](19_patch_merger/README.md) → [20 · 图文注入](20_vision_token_injection/README.md) |
| 文本 block 的两条 mixer 怎样读写缓存 | [07 · Gated Delta Rule](07_gated_delta_rule/README.md) → [08 · 读出门](08_gated_rmsnorm/README.md)，或 [11 · 门控 GQA](11_gated_gqa/README.md) → [09 · M-RoPE](09_rotary_embedding/README.md) |
| 想把伪代码和实测张量逐层对上 | [视觉 block 0、文本层 0 和 3、Patch Merger 的整层重放](layer_validation.md) · [逐算子报告](validation.md) |

导读中的图保留了 SVG 和可编辑 Mermaid 源文件。[图示文件](inference-diagrams/) · [算子笔记总览](README.md)
