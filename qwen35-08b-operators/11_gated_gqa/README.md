# 门控 GQA · 共享历史条目，每个查询仍独立取值

## 1. 几路查询共享一本资料，结果会一样吗

桌上只有一本目录。一个人在找方块的颜色，一个人在找它的形状。目录和内容来自同一份资料，但两次查询可以翻到不同页，拿回不同的信息。给每个查询都复制一本目录当然也行，只是你需要保存更多份。GQA 保留了多种查找方式，同时让其中几路共享记录。

要知道共享的边界在哪里，可以问两句。第一句是「如果两路使用相同 K 和 V，为什么结果还能不一样？」第二句是「如果希望让某个读回的通道弱一点，应该改查找时对记录的权重，还是在读完以后乘一个通过量？」Qwen 的文本全注意力恰好要做这两件事，且发生在两个不同的轴上。

本文从一个 query 头读两条记录开始，再增加第二个 query 共享同一份 K/V。最后回到实际第 3 层，将 8 个查询头、两个缓存头、部分旋转和输出门全部放入同一个算例。

## 2. 先分开查询、目录和内容三条向量

Query 表示当前席位需要寻找的方向，key 给每条历史记录一个可以打分的方向，value 则是实际要加权取出的内容。点积只沿头宽内的通道求和。Softmax 对 key 位置分配权重。因果 mask 决定哪些槽可以参加这一轮竞争。头轴是在同一 query 位置上并行维护多组方向与读取方式，不能拿它替代位置轴。

### 2.1 一条记录的 key 和 value 为什么可以不同

如果在相册里找蓝色，适合给每张图片一个能与「蓝」比较的方向。但读回结果时，也许还需要形状、边缘、位置等信息。检索时用于匹配的 K 和匹配之后读取的 V 可以由不同权重生成。用相同的内容行作输入，两个 Linear 各自解决自己的问题。当前 query 也是另一份由输入生成的方向。

因此，三条投影的形状即使碰巧一样，也不意味着具有同样职责。看实际张量时，可以沿这个过程把最后一轴分清：

| 子步骤 | 问题 | 留下的坐标 |
| --- | --- | --- |
| Q 与每条 K 点积 | 这条记录有多匹配 | key 槽 |
| Softmax | 要从每条合法记录取多少 | 仍是 key 槽 |
| 加权累加 V | 这些内容合成后是什么 | value 通道 |
| 拼头后输出门 | 哪些读回通道需要调整 | 拼头通道 |

后两种乘法的轴不同。这正是 GQA 权重与输出 gate 的分界。

---

## 3. 写出某个 query 头怎样读共享 KV

令 $q_{t,h}$ 为第 $h$ 个 Q 头在位置 $t$ 的向量，$k_{j,r},v_{j,r}$ 为第 $r$ 个 KV 头在历史位置 $j$ 的向量。每个 KV 头服务 $G=H_q/H_{kv}$ 个连续 Q 头，$r(h)=\lfloor h/G\rfloor$。

$$
s_{h,t,j}=\frac{q_{t,h}^\top k_{j,r(h)}}{\sqrt{D}}+M_{t,j},\;\;
p_{h,t,:}=\operatorname{softmax}_j(s_{h,t,:}),\;\;
c_{t,h}=\sum_j p_{h,t,j}v_{j,r(h)}.
$$

$D$ 为头宽，$M$ 为加性因果 mask，$c$ 为每个头的读取结果。拼头后的 $c_t$ 与输出门分数 $z_t$ 同宽。然后计算

$$
y_t=W_o\left(c_t\odot\sigma(z_t)\right),
$$

其中 $W_o$ 将拼头信号投影回残差流宽度，$\odot$ 表示逐元素乘。

## 4. 从分头、相位到可见集合，一路走完 mixer

### 4.1 先拆出 query 和输出门

本模型的 `q_proj` 输出 `[...,8×512]`。每个头的 512 维先放 256 个 query 分量，再放 256 个门分量。因此应先 reshape 到 `[...,8,512]`，再在头内一分为二。直接把 4096 维从中对半切会把前几头的门当成 query，后几头的 query 当成门。

随后 Q、K 按各自的 256 维头做 RMSNorm，再对前 64 维做 M-RoPE。V 沿用原投影。query 的相位既由自己的位置决定，也会在后续与缓存中已旋转的 key 比较。

### 4.2 用重复的方式实现共享

头 0 到 3 对应 KV 头 0，头 4 到 7 对应 KV 头 1。朴素实现让 K/V 沿头轴各重复四份，临时做到两边都有 8 个头。重复的资料相同，查询向量各有各的值，分数表便会不同。缓存仍保持原有两头，内存里的重复只发生在朴素计算阶段。

### 4.3 把 query 的一行分数算出来

沿通道做点积。若按独立、近似零均值且单位方差的分量粗略估计，各乘积方差为 1，和的方差随 $D$ 增长。除以 $\sqrt D$ 后，量级更易控制。这一估计说明缩放从何而来。实际模型的 Q/K 已有逐头归一化和旋转，缩放仍按配置应用。

未来位置由 mask 加入 $-\infty$，合法位置在 Softmax 里分一单位权重。矩阵 `weights @ v` 沿 key 轴求和，结果最后的轴才重新变为 value 通道。把各个头的结果按同一顺序拼好，再乘 Sigmoid 输出门。最后投影回残差流。

### 4.5 两种位置索引别在 mask 中互换

在实际图文 prefill 中，图像的 16 个物理槽是 4–19。它们在 M-RoPE 中使用合并网格的 T/H/W 坐标。比如物理槽 4 的位置是 $(4,4,4)$，物理槽 5 的位置为 $(4,4,5)$，它们的 T 值都为 4。但当 query 在槽 4 时，槽 5 仍是未来。若拿 T 值代替物理位置去做判断，便会将这两个位置错误地互视。

因此 Q/K 是先按各自的三轴坐标旋转，得分的可见范围再按物理序列轴控制。decode 时新槽为 41，三轴坐标却都是 29。缓存追加操作增加时间轴的实际长度 1，不会因为坐标偏移 $-12$ 而删减任何缓存或改变添加位置。[图文注入](../20_vision_token_injection/README.md)

### 4.6 把一次带掩码的矩阵乘法按形状逐步展开

对于第 3 层 prefill，Q 已经是 `[B,8,41,256]`，重复后 K 同形。交换 K 的最后两个轴得到 `[B,8,256,41]`。矩阵乘法沿 256 个通道求和，得到 `[B,8,41,41]`。把 mask 做成 `[B,1,41,41]` 可以复用到所有头。注意力概率还保留 query 和 key 两个时间轴。

V 重复后形状 `[B,8,41,256]`。它与 `[B,8,41,41]` 的权重相乘时，前者中间的 41 是 key 轴，后者的最后一轴也只是 key 轴。由此得到 `[B,8,41,256]`，最后一轴已不再是位置。将第 1 轴与第 2 轴交换再 reshape，才能把 8 个头的 256 通道放到同一位置的 2048 维向量。用同样三个式子处理首步 decode 时，只把 `Tq` 改为 1、`Tk` 改为 42，最后仍能复用合头后的输出投影。

---

## 5. 用两个头共享两条记录算到输出

取单个 query 位置，两条可见历史，各头只用一个通道展示读取过程。设 $k_0=0,k_1=1$，$v_0=2,v_1=6$，两个 query 分别为 $\log3,-\log3$。这里从已经进入点积的向量开始，略去前面的投影和位置变换。

| 头 | 分数 | 指数权重 | 归一化 | 读出 |
| --- | --- | --- | --- | --- |
| 0 | $(0,\log3)$ | $(1,3)$ | $(1/4,3/4)$ | $2/4+18/4=5$ |
| 1 | $(0,-\log3)$ | $(1,1/3)$ | $(3/4,1/4)$ | $6/4+6/4=3$ |

因 Softmax 允许平移，第 1 头也可等价写成 $(\log3,0)$。拼起来得到 $c=(5,3)$。若门的原始分数为 $(0,\log3)$，通过比例便为 $(1/2,3/4)$，读出变成 $(2.5,2.25)$。再选一个单行输出权重 $W_o=[2,-1]$，就得到 $2\cdot2.5-2.25=2.75$。

若这个 query 实际位于槽 0，引入因果 mask 后只能看见 $k_0$，两头的权重都变为 $(1,0)$，读出都等于 2。门仍按照各头分数分别工作，输出投影前变为 $(1,1.5)$。由此可以逐项核查共享、mask、输出门分别决定什么。

### 5.1 从 prefill 的三角形手算走到 decode 的一行

先只保留这个玩具例子里的一个 Q 头，令已经出现的槽 0 和槽 1 各有一条 K/V。Prefill 的两个 query 会产生一个 2×2 表，但第 0 行只看第一列。第 1 行可看两列。若它的分数为 $(0,\log3)$，权重即 $(1/4,3/4)$。

现在进入 decode，新槽 2 送来 $k_2=0,v_2=10$，取新 query $q_2=\log3$。真实的 K/V 时间轴由长度 2 变 3，只有当前的 Q 是新计算的。它看见的分数依次是 $(0,\log3,0)$，指数权重为 $(1,3,1)$。除以 5 得 $(0.2,0.6,0.2)$，读出 $0.2\cdot2+0.6\cdot6+0.2\cdot10=6$。此时并不需要为前两个 query 重新算分数。

| 计算阶段 | Q 位置数 | 缓存 K/V 位置数 | 每头分数表 |
| --- | ---: | ---: | --- |
| Prefill | 2 | 2 | 2 行 × 2 列，屏蔽右上角 |
| 单步 decode | 1 | 3 | 1 行 × 3 列，当前行可访问三列 |

### 5.2 固定一个位置，看共享节省了哪部分

假设有 8 个 Q 头和 2 个 KV 头，头宽 256。当前 query 仍有 $8\times256=2048$ 个数，打分也仍然有 8 路。要保存一个历史位置时，K 和 V 各自只有 $2\times256=512$ 个数。若按 8 个 Q 头各存一套 K/V，需要 $2\times8\times256$ 个数。实际形状变成前者的四分之一。这个差异乘上历史长度，会直接体现在缓存大小中。

### 5.3 用两种不同的输入去测「门的拆分」

令一个玩具 `q_proj` 输出为 $[10,11,12,13,20,21,22,23]$。两个头，每个头的头宽为 2。先 reshape 成两行 $[10,11,12,13]$、$[20,21,22,23]$。按照真实布局，第 0 头的 query 是 $(10,11)$，门是 $(12,13)$，第 1 头的 query 是 $(20,21)$，门是 $(22,23)$。因此合门结果为 $[12,13,22,23]$。若直接从原 8 个数切成 4 与 4，会把第二头的 query 散落到门中。

```python
from importlib import import_module
import numpy as np

split = import_module("11_gated_gqa.impl").split_query_gate
raw = np.array([[[10, 11, 12, 13, 20, 21, 22, 23]]])
q, gate = split(raw, num_heads=2, head_dim=2)
np.testing.assert_array_equal(q, [[[[10, 11], [20, 21]]]])
np.testing.assert_array_equal(gate, [[[12, 13, 22, 23]]])
```

## 6. 把共享与门控画成两个观察层次

![合成样例的两个 query 头用同一组 K/V，却得到不同的加权结果](concept.png)

左图每一行是一个 query 自己的权重，列是共享的两个 key。右图先列读出值，再列乘输出门后的值。改变门只会影响右图第二行，第一个 Softmax 权重矩阵已经算完了。

### 6.1 对比一个最小的分组表

令 Q 头数为 4。多头注意力按 `[0,1,2,3]` 对应 4 套 KV。MQA 完全共享，映射为 `[0,0,0,0]`。若其中每 2 个一组，GQA 的映射为 `[0,0,1,1]`。如果写成交错的 `[0,1,0,1]`，也满足每套用两次，但变成另一种权重与查询头的配对，对现有 checkpoint 会算错。

| 模式 | Q 头数 | KV 头数 | 第 2 个零基 Q 头对应哪一份 |
| --- | ---: | ---: | ---: |
| MHA | 4 | 4 | 2 |
| GQA（两头一组） | 4 | 2 | 1 |
| MQA | 4 | 1 | 0 |

Qwen3.5-0.8B 把每组扩大为 4 个，实作中的 `repeat_interleave` 或 NumPy 的 `np.repeat` 按连续头做的是上述映射。用 `tile` 重复整张头表则会交错，形状虽然仍对，内容已经错了。

### 6.2 输出门发生在「读到了哪些记录」之后

假设四个 value 通道有加权和 $(4,-3,2,1)$。将通道门换成 $(0.25,0.5,0.75,0.5)$，得到 $(1,-1.5,1.5,0.5)$，未改变任何一条历史记录在 Softmax 里的权重。如果要改变某条记录被读多少，应改的是与该 query 的匹配或 mask，而不是最后的通道门。

输出门也能对两个使用同一份 KV 的头给予不同调节。原因是 gate 从 q_proj 的另一份头内分量得到。真实 `q_projected.npy` 的参考切片经过单独验证，图中的门对照的是合头之后的 C 轴。

---

## 7. MHA、MQA、GQA 为什么存的记录数不同

标准的多头注意力为各个头配备各自的 Q/K/V。MQA 让所有 query 共用一组 K/V。Ainslie 等人的 GQA 介于两者之间，让组内的 query 专属，组内的 K/V 共享。对这个 checkpoint 来说，缓存头数为 2，Q 头数为 8，减少的是历史 key/value 的复制。读不同权重的能力来自不同的 query。Qwen 还在合头输出上放了一条由当前输入生成的 Sigmoid 门，这是本模型这一分支的额外路径。[GQA](https://arxiv.org/abs/2305.13245) · [Qwen3.5-0.8B 模型卡](https://huggingface.co/Qwen/Qwen3.5-0.8B)

### 7.3 为什么通常缓存两头而不是扩展完的八头

将一条历史 K/V 重复四次会得到完全相同的四条副本。因此可以从相同的两头缓存按需求创建临时视图或在计算里映射头组。本章的朴素实现真的使用 `np.repeat`，让其索引容易跟踪。模型内核可以采用别的方式实现同一组数学打分。无论选择哪种实现，具备位置含义的历史 key/value 只需要被保存一次。

数学上的共享有两个可分别检查的结果。第一，Q 头并没有减少，Softmax 权重仍有 8 组。第二，每个历史位置存的 K/V 只有 2 组。真实 `ref_weights.npy` 和 `k.npy` 的形状正好对应这两条性质。因此讨论 GQA 的缓存收益时，先数 K/V 头，而不是单凭看到 8 个概率矩阵就算缓存也是 8 份。

### 7.4 与前面三个 DeltaNet 层的对接

第 0、1、2 层各自先按位置从混合状态读取上下文。它们给下一层的仍是一张长 41 的 residual 表。来到第 3 层后，再从此刻每条行投影出 Q/K/V 并构建可访问的历史槽。这不是将 DeltaNet 递归矩阵直接转成 K/V。两类层通过 residual 传活化，自己缓存留给自己的下一时间步。同样的一组图像与文字形状就在这两套接口之间不断交换。

---

## 8. 第 3 层从 41×41 走到 1×42

| 量 | prefill | 首步 decode |
| --- | --- | --- |
| 分头 Q | `[1,8,41,256]` | `[1,8,1,256]` |
| 缓存中的 K/V 各一份 | `[1,2,41,256]` | `[1,2,42,256]` |
| attention 权重 | `[1,8,41,41]` | `[1,8,1,42]` |
| 输出门前后合头向量 | `[1,41,2048]` | `[1,1,2048]` |
| 整个 mixer 的输出 | `[1,41,1024]` | `[1,1,1024]` |

Prefill 允许后面的文字 query 访问前面的图像槽。第 3 层的图像 K/V 已经在前三个 DeltaNet block 中更新过。首步 decode 的时间方向延续成 42 条 K/V，当前只算一条 Q。为独立验证门控和读取，参考样本使用已经归一化、旋转好的 Q/K，也带真实的注意力 mask，全 mixer 重放则从完整的 projection 开始。

![真实文本注意力的因果结构与最后一行输出门](figure.png)

### 用真实的一个通道重算 GQA 输出门

取文本第 3 层、prefill 物理槽 22、Q 头 0 的第 0 个 value 通道。这一路共享 KV 头 0。用 `ref_weights.npy[0,0,22,:]` 与 `v.npy[0,0,:,0]` 相乘，前五项贡献如下。

| key 槽 | 对通道 0 的贡献 |
| ---: | ---: |
| 0 | -0.009236 |
| 1 | 0.000408 |
| 2 | -0.000335 |
| 3 | -0.003506 |
| 4 | -0.029814 |

全部 41 项加起来约为 $0.226493$，其中未来槽贡献零。再从 `q_projected.npy` 切出第 0 头的门。对应原始门分数约为 $-2.246972$，Sigmoid 是 $0.095611$。所以该通道送入输出投影前约为 $0.226493\cdot0.095611=0.021655$。真实的 `ref_output.npy[0,22,0]` 也为这个值。这样可以把一行权重、拼头前的 value 加权和和拼头后的通道门逐次对上。

另看 decode，`k.npy` 的前 41 个位置与 prefill 的 K 缓存一致。新增的槽在最后一列。当前 query 却依然只有一行，于是 KV 可以跨阶段复用而不需要复制 Q 的历史。

## 9. 将投影、相位、拼头和门展开为 NumPy

```python
"""11 · 门控 GQA · 共享历史条目，每个查询仍独立取值。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

from importlib import import_module

import numpy as np

sigmoid = import_module("04_activations.impl").sigmoid
softmax = import_module("10_softmax.impl").softmax
linear = import_module("02_linear.impl").linear
rms_norm = import_module("03_normalization.impl").rms_norm
rotate = import_module("09_rotary_embedding.impl").rotate


def split_query_gate(projected, num_heads, head_dim):
    per_head = projected.reshape(*projected.shape[:-1], num_heads, 2 * head_dim)
    q, gate = np.split(per_head, 2, axis=-1)
    merged_gate = gate.reshape(*projected.shape[:-1], -1)
    return q, merged_gate


def attention(q, k, v, mask=None):
    """Q/K/V 为 [B,H,T,D]，返回 [B,T,H,D] 及各头权重。"""
    group = q.shape[1] // k.shape[1]
    k = np.repeat(k, group, axis=1)
    v = np.repeat(v, group, axis=1)
    scores = (q @ k.swapaxes(-1, -2)) / np.sqrt(q.shape[-1])
    if mask is not None:
        scores += mask
    weights = softmax(scores)
    context_by_head = weights @ v                  # [B,H,Tq,Dv]
    return context_by_head.swapaxes(1, 2), weights  # [B,Tq,H,Dv]


def gated_gqa(q, k, v, q_projected, mask=None):
    _, gate = split_query_gate(q_projected, q.shape[1], q.shape[-1])
    context, weights = attention(q, k, v, mask)
    merged = context.reshape(gate.shape)
    gated = merged * sigmoid(gate)
    return gated, weights


def full_mixer(x, weights, cos, sin, mask, previous_kv=None):
    """0.8B 的完整 GQA mixer，x 已经过 decoder 的输入 RMSNorm。"""
    projected = linear(x, weights["q_proj.weight"])
    q, _ = split_query_gate(projected, 8, 256)
    k = linear(x, weights["k_proj.weight"]).reshape(*x.shape[:2], 2, 256)
    v = linear(x, weights["v_proj.weight"]).reshape(*x.shape[:2], 2, 256).swapaxes(1, 2)
    q = rms_norm(q, weights["q_norm.weight"]).swapaxes(1, 2)
    k = rms_norm(k, weights["k_norm.weight"]).swapaxes(1, 2)
    q = rotate(q, cos[:, None], sin[:, None])
    k = rotate(k, cos[:, None], sin[:, None])
    if previous_kv is not None:
        old_k, old_v = previous_kv
        k = np.concatenate((old_k, k), axis=2)
        v = np.concatenate((old_v, v), axis=2)
    gated, _ = gated_gqa(q, k, v, projected, mask)
    return linear(gated, weights["o_proj.weight"]), (k, v)
```

`split_query_gate` 明确按 `[..., heads, 2*head_dim]` 拆。`attention` 核心复用 `softmax`，先重复 K/V、转置键的最后两轴，给 `[B,H,Tq,Tk]` 求权重。然后 `weights @ v` 将 key 轴换成 value 通道。`gated_gqa` 先合头再乘门。全 mixer 则负责从实际权重做 Q/K/V 投影、归一化和 RoPE，并把旧缓存和新 K/V 沿位置轴拼接。

### 运行与对照

在算子集合根目录运行以下命令。共享校验入口读取本章旁边的 `.npy` 文件，比较每一张输出的形状、最大绝对误差和相对 L2。

```powershell
python -B -m 11_gated_gqa.impl
```

参考用例中的完整张量与误差见[逐张量验证报告](../validation.md)。

#### `decode`

| 本地文件 | 角色 | 形状 |
| --- | --- | --- |
| [k.npy](reference/decode/k.npy) | 输入、参数或索引 | `[1,2,42,256]` |
| [mask.npy](reference/decode/mask.npy) | 输入、参数或索引 | `[1,1,1,42]` |
| [out_rows.npy](reference/decode/out_rows.npy) | 输入、参数或索引 | `[32,2048]` |
| [q.npy](reference/decode/q.npy) | 输入、参数或索引 | `[1,8,1,256]` |
| [q_projected.npy](reference/decode/q_projected.npy) | 输入、参数或索引 | `[1,1,4096]` |
| [ref_output.npy](reference/decode/ref_output.npy) | PyTorch 参考输出 | `[1,1,2048]` |
| [ref_projected.npy](reference/decode/ref_projected.npy) | PyTorch 参考输出 | `[1,1,32]` |
| [ref_q_raw.npy](reference/decode/ref_q_raw.npy) | PyTorch 参考输出 | `[1,1,8,256]` |
| [ref_weights.npy](reference/decode/ref_weights.npy) | PyTorch 参考输出 | `[1,8,1,42]` |
| [v.npy](reference/decode/v.npy) | 输入、参数或索引 | `[1,2,42,256]` |

#### `prefill`

| 本地文件 | 角色 | 形状 |
| --- | --- | --- |
| [k.npy](reference/prefill/k.npy) | 输入、参数或索引 | `[1,2,41,256]` |
| [mask.npy](reference/prefill/mask.npy) | 输入、参数或索引 | `[1,1,41,41]` |
| [out_rows.npy](reference/prefill/out_rows.npy) | 输入、参数或索引 | `[32,2048]` |
| [q.npy](reference/prefill/q.npy) | 输入、参数或索引 | `[1,8,41,256]` |
| [q_projected.npy](reference/prefill/q_projected.npy) | 输入、参数或索引 | `[1,41,4096]` |
| [ref_output.npy](reference/prefill/ref_output.npy) | PyTorch 参考输出 | `[1,41,2048]` |
| [ref_projected.npy](reference/prefill/ref_projected.npy) | PyTorch 参考输出 | `[1,41,32]` |
| [ref_q_raw.npy](reference/prefill/ref_q_raw.npy) | PyTorch 参考输出 | `[1,41,8,256]` |
| [ref_weights.npy](reference/prefill/ref_weights.npy) | PyTorch 参考输出 | `[1,8,41,41]` |
| [v.npy](reference/prefill/v.npy) | 输入、参数或索引 | `[1,2,41,256]` |

### 9.1 在代码里手动展开一个单 batch 小张量

```python
from importlib import import_module
import numpy as np

attention = import_module("11_gated_gqa.impl").attention
q = np.array([[[[np.log(3)]], [[-np.log(3)]]]])   # [1,2,1,1]
k = np.array([[[[0.], [1.]]]])                  # [1,1,2,1]
v = np.array([[[[2.], [6.]]]])
context, weights = attention(q, k, v)
np.testing.assert_allclose(weights[0, :, 0, :], [[.25,.75], [.75,.25]])
np.testing.assert_allclose(context[0, 0, :, 0], [5., 3.])
context_masked, _ = attention(q, k, v, np.array([[[[0., -np.inf]]]]))
np.testing.assert_allclose(context_masked[0, 0, :, 0], [2., 2.])
```

Q 的 `Tq=1`，K/V 的 `Tk=2`。这个例子既能看出共享头没有把两个 query 混在一起，也能确认新槽的查询可以读取较长的一份缓存。对本地模型只需把宽度换成 256、头数换成实际配置，同一段 NumPy 仍按相同的轴运算。

---

### 9.2 要分别核对哪四份参考结果

第一份是 `ref_q_raw.npy`，它验证 query 与 gate 拆分刚结束的 query。第二份 `ref_weights.npy` 验证给定实际 Q/K 和 mask 后的查找。第三份 `ref_output.npy` 核对读出拼头后又乘过输出门的向量。第四份 `ref_projected.npy` 比对输出投影所挑的前 32 个通道。

| 检查失配发生在哪一份 | 先沿什么地方查 |
| --- | --- |
| q_raw | `q_proj` 输出如何分头并在头内切分 |
| weights | Q/K 边界、头分组、缩放与 mask |
| output | V 与权重的乘法、拼头顺序、输出门 |
| projected | 输出权重的原始行号以及转置方向 |

四条都过后，仍可以再用整层重放从前一个 RMSNorm 结果开始，把真实的从投影到缓存追加全部串起来。独立保存的阵列方便先在一个局部边界定位，再回到完整链路。

---

## 10. 先查头映射，再查可见键，再查输出门

1. **整段平切 Q 与 gate。** 本模型两份 256 维在每个头内部成对。
2. **按交替而不是连续分组重复 KV。** 正确映射为头 0 到 3 共享第一头，4 到 7 共享另一头。
3. **在 Softmax 后再做因果屏蔽。** 正确顺序是先屏蔽，再在真正可见的 key 上归一化。
4. **给 V 也旋转。** 位置旋转用于 Q/K 匹配，V 保持投影出来的内容。
5. **把输出门乘在权重矩阵上。** 此处 Sigmoid 是拼头后的通道门。

检查单头时先确定它读哪一个 KV 组，检查多头时再追合头、输出门与投影。
