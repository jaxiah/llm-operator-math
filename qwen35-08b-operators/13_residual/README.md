# 残差连接 · 一个 block 怎样在原有表示上逐次修订

## 1. 在已有表示上加一份修订

有一张图需要连续做两处修订。先把轮廓处加厚，再按加厚后的结果补阴影。若补阴影的人拿的是修改前的原图，最后即使把两份修改叠加，阴影位置也可能不合适。Transformer block 中的两次残差相加有相似的依赖：第一条分支把上下文加回原表示，第二条分支从这个更新过的表示出发。

在 Qwen 的文本层里可以遇到两种名字很不同的 mixer，视觉层又使用普通 self-attention。它们都在一处相加完成后，把更新后的行交给第二个归一化和前馈层。因此不用先明白所有注意力公式，也能把一个 block 的两条外部路径画出来。

本文先用两维向量跟住两个加号，随后故意将 MLP 接到旧输入，看看差别在哪出现。再回到本次真实图文前向，用第二个 Norm 的输入和最终层输出作为两个观察点。

## 2. 先画两条路径，再问加的是什么

两个同维向量可以逐坐标相加。若把一层写成若干函数的复合，第二个函数得到的是前一个函数的输出。Pre-norm 说的是每条分支先归一化再进入计算，而分支外的直通路径已经给出了原来的输入。

## 3. 写出同一个 block 的两个残差式

令 $x$ 为 block 的输入 residual，$N_1,N_2$ 为两次各自独立的归一化，$F$ 为 token mixer，$G$ 为 MLP。定义

$$
u=F(N_1(x)),\quad h=x+u,\quad
v=G(N_2(h)),\quad y=h+v.
$$

这里 $x,u,h,v,y$ 都有同一形状 `[..., D]`，内部子层可以通过投影临时改变特征数，最后一步要回到 $D$。第一个和第二个 Norm 各自有一份参数。

### 3.1 用一个标量看 Norm 放在路径里的位置

取输入 $x=2$，把玩具的 $N(x)$ 简化成 $x/2$，计算分支 $F(z)=3z$。在 pre-norm 结构中，直通的量 $x=2$ 保持，分支用 $N(x)=1$ 产生 3，合成 $2+3=5$。若先加再归一化，用 $N(x+F(x))$ 则是 $(2+6)/2=4$。这个标量模型仅用于画位置，真实 LayerNorm 或 RMSNorm 会从较长的一行计算统计量。

两种结构里的运算符都叫 Norm，而统计输入和保留的路径不同。读预训练模型源码时，要跟到赋值顺序才知道当前层使用哪种。本地视觉与文本 block 都是前一种外框：Norm 在分支里面。

### 3.2 如果一条分支不改变当前坐标

设第一分支返回零向量。第一个加法便把 $x$ 直接送给第二分支。如果第二分支也没有改动，整个层从输入到输出都是恒等。这个边界对读真实 block 有帮助。当某个前馈通道的门很小，这个局部修订可以很小；它的残差坐标仍从直通路径流过，而不是把已有特征整个清零。

---

## 4. 沿第一次相加走到第二条分支

### 4.1 第一个 Norm 只在分支上

从 $x$ 分成两条线。一条直接保留 $x$，一条经过 $N_1$ 再做 token mixer。等待分支输出 $u$ 后，在相同位置、相同通道上相加得到 $h$。若这个分支输出零，加法仍留下原来的 $x$。

### 4.2 第二个 Norm 看到的是 $h$

现在底图已经带上新的上下文。第二个分支输入 $N_2(h)$，因为 MLP 应该加工已经融入 mixer 信息的 token。第二次相加仍保留 $h$。把它改成 $G(N_2(x))$ 会让第二条分支跳过第一次更新的信息。

### 4.3 区分深度传播和时间缓存

文本 mixer 还写一份供同层下一 token 使用的缓存。$h$ 和 $y$ 属于这一批当前位置的 residual 张量，$y$ 向上成为下一个 block 的输入。DeltaNet 的 $S$ 或 GQA 的 K/V 则沿时间回到原来的 block。它们在代码里通常都出自一次 forward，但职责和形状不同。

## 5. 比较加错输入时会出现的结果

设 $x=(2,-1)$，第一次的分支输出 $u=(1,2)$。先算
$h=(2+1,-1+2)=(3,1)$。
第二次分支从这个 $h$ 得到 $v=(-2,1)$。最终
$y=(3-2,1+1)=(1,2)$。

| 阶段 | 通道 0 | 通道 1 |
| --- | ---: | ---: |
| 原始输入 $x$ | 2 | -1 |
| mixer 增量 $u$ | 1 | 2 |
| 第二个 Norm 的输入 $h$ | 3 | 1 |
| MLP 增量 $v$ | -2 | 1 |
| block 输出 $y$ | 1 | 2 |

若错误地做成 $x+v=(0,0)$，第一条修订就没有进入最终结果。即便写成 $x+u+v$，仍要确认 $v$ 确实由 $h$ 而来。代数上的加法相加顺序和具体函数的输入依赖是两个问题。

### 5.1 让第二条分支明确依赖第一次修订

暂时将 Norm 当作恒等映射。取 $x=(2,-1)$，第一次分支 $F$ 加入 $u=(1,2)$，得到 $h=(3,1)$。把第二分支做成 $G(z)=(2z_0,0)$。它读 $h$ 时返回 $(6,0)$，最后为 $(9,1)$。误把分支接到 $x$ 上时，返回 $(4,0)$，即使仍将它加到正确的 $h$ 上，最终也变为 $(7,1)$。

表面看两条路线都做两次相加、每次形状都一样。在这个测试里结果不同，根因是第二次分支计算的**输入张量**不同。观察 PyTorch dump 时，应看到 `ref_after_mixer.npy` 和后一个 Norm 的输入是同一结果。

### 5.2 看两层时怎样沿深度累加

假设 block 0 给 $x$ 增量 $r_0(x)=u_0+v_0$。block 1 的输入是 $x+r_0(x)$，其增量可记为 $r_1(x+r_0(x))$。最终

$$
y=x+r_0(x)+r_1(x+r_0(x)).
$$

这个式子把直接保留的原始路径和相继计算的修订项摆到一起，但后项的输入已经混入前一项的信息。如果每层只展开成一个相互独立的 $\sum_i r_i(x)$，便遗漏了随深度不断变化的上下文。

### 5.3 实际对比为什么能定位两个边界

第一份参考 `ref_after_mixer` 直接作为第二次分支计算的输入。它出错时可以先检查 mixer 的出口和第一次加法。若它已相等而 `ref_output` 出现误差，就能把视线移到第二条分支及其加法。这次逐算子验证使用采集到的真分支输出，两次相加可单独定位。也是为什么整层额外重放值得保留，它会重新求出分支值。

## 6. 从向量箭头看增量怎样叠加

![两次残差增量分别从 x 和 h 的终点出发](concept.png)

第一张图拿 $x$ 作起点再加 mixer 向量。第二张从 $h$ 出发，加 MLP 向量。两次的箭头颜色表示分支，端点表示真正传上去的新 residual。另一种理解是复合 $x\mapsto x+F(N_1(x))$ 与 $h\mapsto h+G(N_2(h))$。

## 7. 为什么深层 block 需要直通路径

ResNet 工作让参数化分支学习相对输入的修正。把它用于多层序列模型，主路径可直接传递表示，而分支改变需要变化的部分。若加入的是可微分支 $f$，则单次更新对输入的雅可比为 $I+J_f$，其中 $I$ 来自直通路径。这个等式说明存在一条直接的导数通道，整网的行为仍取决于所有层和归一化。[Deep Residual Learning](https://arxiv.org/abs/1512.03385) · [Transformer 中的 LayerNorm 位置](https://arxiv.org/abs/2002.04745)

### 7.1 「加法形状一致」是一个有用的实现检查

视觉 attention 内部有 `[H,P,P]` 的权重、`[P,H,d]` 的 context，最后还要合头并投影为 `[P,768]`。文本 DeltaNet 内部有 `[B,H,Dk,Dv]` 的状态和 `[B,T,H,Dv]` 的读出，二者都不能直接写到 residual。加法被设在输出宽度对齐之后。因此当调试看到 residual 加法报形状不匹配，先不应用广播掩盖它，应往前查是否少了合头、输出投影或者转轴。

---

## 8. 把共同外框套回三个真实 block

| 分支 | 第一条修订 | 第二条修订 | 一行宽度 |
| --- | --- | --- | ---: |
| 视觉 block 0 | LayerNorm → 视觉自注意力 | LayerNorm → GELU MLP | 768 |
| 文本层 0 | RMSNorm → Gated DeltaNet | RMSNorm → SwiGLU | 1024 |
| 文本层 3 | RMSNorm → 门控 GQA | RMSNorm → SwiGLU | 1024 |

![本次第 0 层的实际 residual、两次分支与相加结果](figure.png)

参考文件中有这三种 block 的 prefill，也有两种文本 block 的首步 decode。逐算子验证直接用真正的分支输出来重放加法，整层重放是另一层对照，用真实权重重新计算两条支路。[整层重放](../layer_validation.md) · [完整推理导读](../inference-walkthrough.md)

### 一行真实 residual 怎样经过两个加号

文本第 0 层、最后一个 prompt 槽的前四个通道如下。各列都是同一个位置，不同行来自不同计算阶段。

| 边界 | c0 | c1 | c2 | c3 |
| --- | ---: | ---: | ---: | ---: |
| $x$ | 0.004608 | 0.012085 | 0.003784 | -0.038818 |
| mixer 增量 | -0.664577 | -0.009142 | -0.053740 | 0.051210 |
| $h$ | -0.659969 | 0.002943 | -0.049956 | 0.012392 |
| MLP 增量 | 0.282640 | -0.001450 | 0.008545 | 0.006512 |
| $y$ | -0.377329 | 0.001493 | -0.041411 | 0.018903 |

第 0 通道第一次从很小的正值变为 $-0.659969$，第二次 MLP 在这个基础上加回 $0.282640$。第 2 通道也可依次相加观察。第 3 通道的末位略受表格四舍五入影响。代码比较的是原始 FP32 数组，这次所有三类 block 的两处加法都与采集完全一致。

## 9. 逐项加法怎样对照到两份实际输入

```python
"""13 · 残差连接 · 一个 block 怎样在原有表示上逐次修订。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

def residual(x, branch):
    """两条路径在同一位置、同一通道逐项相加。"""
    return x + branch
```

`residual(x, branch)` 沿已有坐标逐元素相加。`check` 先把 `mixer` 与 `x` 相加形成 `after_mixer`，这个中间结果对应后一个 Norm 的真实输入。再把真实 `mlp` 加回它，对照整个 block 的输出。两次相加的输入、输出和形状都能在参考文件中找到。

### 运行与对照

在算子集合根目录运行以下命令。共享校验入口读取本章旁边的 `.npy` 文件，比较每一张输出的形状、最大绝对误差和相对 L2。

```powershell
python -B -m 13_residual.impl
```

参考用例中的完整张量与误差见[逐张量验证报告](../validation.md)。

#### `full_decode`

| 本地文件 | 角色 | 形状 |
| --- | --- | --- |
| [mixer.npy](reference/full_decode/mixer.npy) | 输入、参数或索引 | `[1,1,1024]` |
| [mlp.npy](reference/full_decode/mlp.npy) | 输入、参数或索引 | `[1,1,1024]` |
| [ref_after_mixer.npy](reference/full_decode/ref_after_mixer.npy) | PyTorch 参考输出 | `[1,1,1024]` |
| [ref_output.npy](reference/full_decode/ref_output.npy) | PyTorch 参考输出 | `[1,1,1024]` |
| [x.npy](reference/full_decode/x.npy) | 输入、参数或索引 | `[1,1,1024]` |

#### `full_layer`

| 本地文件 | 角色 | 形状 |
| --- | --- | --- |
| [mixer.npy](reference/full_layer/mixer.npy) | 输入、参数或索引 | `[1,41,1024]` |
| [mlp.npy](reference/full_layer/mlp.npy) | 输入、参数或索引 | `[1,41,1024]` |
| [ref_after_mixer.npy](reference/full_layer/ref_after_mixer.npy) | PyTorch 参考输出 | `[1,41,1024]` |
| [ref_output.npy](reference/full_layer/ref_output.npy) | PyTorch 参考输出 | `[1,41,1024]` |
| [x.npy](reference/full_layer/x.npy) | 输入、参数或索引 | `[1,41,1024]` |

#### `linear_decode`

| 本地文件 | 角色 | 形状 |
| --- | --- | --- |
| [mixer.npy](reference/linear_decode/mixer.npy) | 输入、参数或索引 | `[1,1,1024]` |
| [mlp.npy](reference/linear_decode/mlp.npy) | 输入、参数或索引 | `[1,1,1024]` |
| [ref_after_mixer.npy](reference/linear_decode/ref_after_mixer.npy) | PyTorch 参考输出 | `[1,1,1024]` |
| [ref_output.npy](reference/linear_decode/ref_output.npy) | PyTorch 参考输出 | `[1,1,1024]` |
| [x.npy](reference/linear_decode/x.npy) | 输入、参数或索引 | `[1,1,1024]` |

#### `linear_layer`

| 本地文件 | 角色 | 形状 |
| --- | --- | --- |
| [mixer.npy](reference/linear_layer/mixer.npy) | 输入、参数或索引 | `[1,41,1024]` |
| [mlp.npy](reference/linear_layer/mlp.npy) | 输入、参数或索引 | `[1,41,1024]` |
| [ref_after_mixer.npy](reference/linear_layer/ref_after_mixer.npy) | PyTorch 参考输出 | `[1,41,1024]` |
| [ref_output.npy](reference/linear_layer/ref_output.npy) | PyTorch 参考输出 | `[1,41,1024]` |
| [x.npy](reference/linear_layer/x.npy) | 输入、参数或索引 | `[1,41,1024]` |

#### `vision_block`

| 本地文件 | 角色 | 形状 |
| --- | --- | --- |
| [mixer.npy](reference/vision_block/mixer.npy) | 输入、参数或索引 | `[64,768]` |
| [mlp.npy](reference/vision_block/mlp.npy) | 输入、参数或索引 | `[64,768]` |
| [ref_after_mixer.npy](reference/vision_block/ref_after_mixer.npy) | PyTorch 参考输出 | `[64,768]` |
| [ref_output.npy](reference/vision_block/ref_output.npy) | PyTorch 参考输出 | `[64,768]` |
| [x.npy](reference/vision_block/x.npy) | 输入、参数或索引 | `[64,768]` |

### 9.1 一个两行例子核对两条分支的输出位置

```python
from importlib import import_module
import numpy as np

add = import_module("13_residual.impl").residual
x = np.array([[2., -1.], [1., 3.]])
mixer = np.array([[1., 2.], [0.5, -2.]])
mlp = np.array([[-2., 1.], [3., 0.]])
h = add(x, mixer)
y = add(h, mlp)
np.testing.assert_array_equal(h, [[3., 1.], [1.5, 1.]])
np.testing.assert_array_equal(y, [[1., 2.], [4.5, 1.]])
```

这里的 `mlp` 是由 `h` 进入第二条分支已经算出的增量。手算验证保持这个边界，所以只做两个 `add`。若你想同时验证分支该取哪一行作为输入，需要显式写 `mlp = G(N2(h))`，而不是直接用已经给定的参考增量。实际项目中整层重放正好补齐这部分。它把计算出的 $h$ 接进第二个 Norm 和 MLP，并对照 PyTorch 的最终 residual。

---

## 10. 先核对底图是哪一个时刻的张量

1. **加回 Norm 后的向量。** 这个 checkpoint 的 pre-norm 直通分支取的是归一化前的 residual。
2. **第二次从 $x$ 重新开始。** 正确的基底是经历第一次加法的 $h$。
3. **把缓存加进 residual。** 缓存沿时间流向同一层，和 $x,u,h,v,y$ 的空间不同。
4. **放任 NumPy 广播修正形状。** 加法两边应已有相同的 batch、位置和通道语义。

这两条更新式连在一起，就是理解 ViT block 和文本 block 的共同起点。
