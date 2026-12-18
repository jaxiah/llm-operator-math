# Sigmoid、Softplus、SiLU 与 GELU · 一条曲线如何控制一个数

## 1. 当你只想调小负的响应

设一条探测器读出 -1，另一条读出 +1。你希望正响应多留一点，负响应弱一点。最直接的开关是「正数原样通过，负数直接清零」，得到 $(0,1)$。现在考虑把 -1 改为 -0.01，再改为 +0.01。两侧函数都很接近零，但过了零以后，输出对输入变化的响应突然由 0 变成了 1。

能不能让开关在零附近慢慢打开？先不要急着背 SiLU。我们可以让同一个输入同时提供原始值和开度。举例，-1 仍表示方向为负的响应，另有一个约 $0.269$ 的比例决定留下多少。乘起来，输出是 $-0.269$。这样即使输入为负，后面的层仍有机会利用这份方向信息。

到这里会碰见三个容易混在一起的东西：单独的「通过比例」是 Sigmoid，乘回输入后得到 SiLU，换一个用于求比例的概率曲线得到 GELU。Softplus 从同一组指数权重走到另一条路，用它们的总和构造正的时间尺度。本文会让同一个输入分别走这些支路，再回到 Qwen 的实际张量，检查每个分支需要的是开度、带符号的值，还是一个正时间量。

## 2. 先把开度和通过后的值分开

$\exp(x)>0$，它随 $x$ 增长。$\log$ 是它的逆。将两个正权重各除以总和，可以得到两个加起来等于 1 的份额。标准正态的 CDF $\Phi(x)$ 则是从左往右积累到 $x$ 的概率面积，等于随机量 $Z\sim\mathcal N(0,1)$ 满足 $Z\le x$ 的概率。

后面用一个关于硬阈值的期望推到 GELU。期望就是按发生概率对各个可能的输出加权。

### 2.1 先从一个可调的开关试起

把硬开关记为 $g_{\rm hard}(x)=\mathbf 1_{x>0}$。如果输出为 $xg_{\rm hard}(x)$，得到 ReLU。要让这道门慢慢改变开度，可选择 $g_\kappa(x)=\sigma(\kappa x)$。$\kappa>0$ 是门的陡峭程度，同一输入 $x$ 固定，调 $\kappa$ 就能看到三种状态。

- $\kappa=0$ 时，任何输入的开度都相同为 $1/2$，输出是 $x/2$。
- $\kappa=1$ 时，输入自己决定开度，得到 SiLU。
- $\kappa\to\infty$ 时，固定的正、负输入分别趋近全开和全关，乘回 $x$ 后趋近 ReLU。零输入一直输出 0。

取 $x=\pm0.5$ 算三遍。若 $\kappa=0$，响应是 $-0.25,+0.25$。若 $\kappa=1$，开度约 $0.378,0.622$，响应约 $-0.1888,+0.3112$。若 $\kappa=4$，开度约 $0.119,0.881$，响应约 $-0.0596,+0.4404$。看两端如何变化，可以把结果和一开始的硬开关连接起来。本地模型的 SiLU 固定使用 $\kappa=1$，这个参数族只用来说明曲线的来路。

### 2.2 让随机阈值提供另一种比例

若随机阈值 $Z$ 是标准 logistic 分布，$P(Z\le x)=\sigma(x)$；若换成标准正态，就得到 $\Phi(x)$。前一个概率被用在 SiLU，后一个构成 GELU。两个比例在零处都是半数，也都会从 0 平滑增加到 1，但在 $x=-1$ 处分别是约 0.269 与 0.159，所以同一个负信号通过后有不同的幅度。

这里的概率阈值是对公式的一种解释。运行一次模型时，代码返回的是这个期望式确定出来的数。不会额外为每个通道抽一次随机阈值。

---

## 3. 四条曲线各自返回什么

以 $x\in\mathbb R$ 为输入，$\sigma(x)$ 记 Sigmoid，$\Phi(x)$ 记标准正态 CDF。

$$
\sigma(x)=\frac{1}{1+e^{-x}},\qquad
{\rm Softplus}(x)=\log(1+e^x),\qquad
{\rm SiLU}(x)=x\sigma(x),\qquad
{\rm GELU}(x)=x\Phi(x).
$$

GELU 的精确函数取 $\Phi(x)=[1+\operatorname{erf}(x/\sqrt2)]/2$。tanh 版则用

$$
\Phi(x)\approx \frac{1+\tanh(\sqrt{2/\pi}(x+0.044715x^3))}{2}.
$$

这里的近似常数来自论文给出的计算式。后面的 Patch Merger 用精确版本，视觉 block 的 MLP 用 tanh 版本。

## 4. 从两种选择走到两种自门控

### 4.1 从两个正权重得到 Sigmoid

用分数 0 和 $x$ 表示两个选择。指数化得到 $1,e^x$，再把第二个权重除以总和。将分子与分母都除以 $e^x$，就得到 $\sigma(x)=1/(1+e^{-x})$。当 $x=0$ 两个选择同权，结果正好为 $1/2$。

### 4.2 Softplus 把指数权重的总和带回对数域

看刚才的总和 $1+e^x$。取对数就得 Softplus。因为总和大于 1，Softplus 为正。其导数是

$$
\frac{d}{dx}\log(1+e^x)=\frac{e^x}{1+e^x}=\sigma(x).
$$

它在很大的正侧很接近 $x$，在很负的一侧接近 0，可以理解为一条平滑的正部曲线。在 DeltaNet 中，用它来从投影分数构造正的时间步。

### 4.3 把门乘回自己的输入

如果把 $x$ 乘回 $\sigma(x)$，值和门都由同一个输入决定。$x=0$ 时门是 $1/2$，输出仍是零。$x<0$ 时门在 0 与 $1/2$ 之间，输出保留负号、被压向零。不同负值也可能呈现非单调，因为同时在改变 $x$ 和乘数。

### 4.4 从随机阈值得到 GELU

设有一条硬规则：若 $Z\le x$，输出 $x$，否则输出 0。对某个固定输入来说，

$$
E[x\,{\bf 1}_{Z\le x}]=xP(Z\le x)=x\Phi(x).
$$

GELU 使用这条确定的期望曲线。它和 SiLU 一样由输入自己决定通过量，选择的概率曲线分别来自正态 CDF 和 logistic Sigmoid。

### 4.5 从商法则一步步得到 Sigmoid 的斜率

令 $D=1+e^{-x}$，$\sigma=1/D$。$D'=-e^{-x}$，所以

$$
\sigma'(x)=-D^{-2}D'=\frac{e^{-x}}{(1+e^{-x})^2}.
$$

把分母拆成两份，其中一份 $1/(1+e^{-x})$ 就是 $\sigma$。另一份 $e^{-x}/(1+e^{-x})=1-\sigma$。于是导数等于 $\sigma(1-\sigma)$。对于开度在两端趋向 0 或 1 的输入，这个乘积很小。同一份输入分数进一步加大，门已经接近饱和，就不太改变通过量。

SiLU 有两个乘数，$x$ 和 $\sigma(x)$。按乘积法则要保留两项：

$$
\frac{d}{dx}[x\sigma(x)]
=\underbrace{1\cdot\sigma(x)}_{\text{输入本身也在变}}
+\underbrace{x\cdot\sigma'(x)}_{\text{门随输入而变}}.
$$

如果只保留第一项，所有点斜率会是正的，无法解释负轴上的谷底。如果只保留第二项，在原点会预测斜率为 0。实际上 $x=0$ 时第二项为 0，第一项仍为 $1/2$。

### 4.6 三个具体点的斜率怎样算

| 输入 $x$ | $\sigma(x)$ | $x\,\sigma(x)(1-\sigma(x))$ | SiLU 的斜率 |
| ---: | ---: | ---: | ---: |
| -2 | 0.119203 | -0.209987 | -0.090784 |
| 0 | 0.5 | 0 | 0.5 |
| 2 | 0.880797 | 0.209987 | 1.090784 |

在 $x=-2$，第一项是正的 0.1192，第二项是更大的负数 -0.21，所以曲线处于向下走的部分。到 $x=2$，两项都为正，斜率略大于 1。很正以后第二项回到接近 0，斜率又靠近恒等线的 1。把这些值标回图里，能看出「负响应被压小」与「整条函数单调」并非一回事。

---

## 5. 在哪些输入上真正看得出差别

取 $x=-1,0,1$。先有 $e^{-1}\approx0.367879$，所以 $\sigma(-1)=1/(1+e)\approx0.268941$。其 Softplus 为 $\log(1+0.367879)\approx0.313262$，SiLU 则乘回 -1，结果 $-0.268941$。标准正态在 -1 左边的面积约 $0.158655$，从而 GELU 得 $-0.158655$。

| $x$ | Sigmoid 开度 | Softplus | SiLU 输出 | GELU 输出 |
| ---: | ---: | ---: | ---: | ---: |
| -1 | 0.268941 | 0.313262 | -0.268941 | -0.158655 |
| 0 | 0.5 | $\log 2\approx0.693147$ | 0 | 0 |
| 1 | 0.731059 | 1.313262 | 0.731059 | 0.841345 |

以 tanh 版的 $x=1$ 为例，先算 $1+0.044715=1.044715$，乘 $\sqrt{2/\pi}$ 后约为 $0.834$。tanh 约为 $0.682$，再变成 $(1+0.682)/2$，乘上 1 得约 $0.841$。这个列算和精确 GELU 接近。

### 5.1 同是零附近的函数，$\frac12$ 可能有不同的意义

对 Sigmoid，利用 $\sigma'= \sigma(1-\sigma)$，在 $x=0$ 处它的高度是 $\tfrac12$，斜率是 $\tfrac14$。对于 Softplus，零处高度为 $\log2$，斜率为 $\tfrac12$。SiLU 由乘积求导：

$$
\frac{d}{dx}[x\sigma(x)]=\sigma(x)+x\sigma(x)(1-\sigma(x)).
$$

所以 SiLU 在零处的高度是 0，斜率是 $\tfrac12$。GELU 的导数是 $\Phi(x)+x\phi(x)$，其中 $\phi$ 是标准正态密度，故它也有零处高度 0 和斜率 $\tfrac12$。这解释了两条激活在原点附近相似，却不等于两条函数的其他地方都一致。

### 5.2 用两端极限检验写法和数值

当 $x\to+\infty$，Sigmoid 逼近 1，SiLU 与 GELU 的通过量趋向 1，输出分别逼近 $x$。Softplus 可以改写为

$$
\log(1+e^x)=x+\log(1+e^{-x}).
$$

在很大的正数区，第二项接近零。负端时 $\log(1+e^x)\approx e^x$，SiLU 的输出接近带负号的零。这两个极限可用于查错。例如当 $x=1000$，直接算 `log(1+exp(x))` 可能先溢出，数学值仍接近 1000。

### 5.3 用 NumPy 重放极端分数

```python
from importlib import import_module
import numpy as np

acts = import_module("04_activations.impl")
x = np.array([-1000.0, -1.0, 0.0, 1.0, 1000.0])
sigmoid = acts.sigmoid(x)
positive_step = acts.softplus(x)
np.testing.assert_allclose(sigmoid, [0, 0.26894142, 0.5, 0.73105858, 1])
np.testing.assert_allclose(positive_step[[0, 2, 4]], [0, np.log(2), 1000])
```

这些极端值用于演示有限精度下的小数落到 0、大数进入计算的行为。真实计算采用各自稳定的表示，实际激活验证则用采集到的投影范围。

### 5.4 负半轴的浅谷从哪里来

看三项输入 $x=-10,-1,-0.01$。远负处的 $e^{-x}$ 非常大，于是 $x\sigma(x)$ 只有很小的负幅度；快到零时，$x$ 自己已经很小，乘以约 $1/2$ 又只剩很小的负值。中间例如 $-1$ 计算为 $-0.2689$，比两端都低。这个现象可以不靠图先预言，图随后给出谷底在哪里。

令 $f(x)=x\sigma(x)$。利用上一节的导数，

$$
f'(x)=\sigma(x)[1+x(1-\sigma(x))].
$$

有限 $x$ 的 $\sigma(x)>0$。令括号为零，再用 $1-\sigma(x)=1/(1+e^x)$，得到

$$
1+\frac{x}{1+e^x}=0
\quad\Longrightarrow\quad
F(x)=1+x+e^x=0.
$$

$F'(x)=1+e^x$ 始终为正。算 $F(-2)=-1+e^{-2}<0$，$F(-1)=e^{-1}>0$，所以只有一个根在两者之间。若从 $-1$ 做 Newton 更新，

$$
x_{\rm next}=x-\frac{1+x+e^x}{1+e^x}.
$$

| 迭代输入 | $F(x)$ 近似 | 下一点 |
| ---: | ---: | ---: |
| -1.000000 | 0.367879 | -1.268941 |
| -1.268941 | 0.012188 | 约 -1.278455 |
| 约 -1.278455 | 接近 0 | -1.278465 |

在根处有 $e^x=-1-x$，所以 $x\sigma(x)=1+x\approx-0.278465$。这也解释了它不是单调函数，从很负的 $x$ 朝零走，输出先更负，然后回升。类似地，GELU 在远负处也会趋向 0，但曲线来自不同的 CDF。

![SiLU 的开度、负半轴浅谷以及门陡峭程度的合成对照](silu-gate.png)

这张图的大致顺序是先看开关极限，再找斜率为零的位置。负半轴有浅谷是可导性与输入自己作乘数共同带来的现象。真实 Qwen 的两个读出门用途则可以按第 8 节的分支名称分别确认。

### 5.5 为什么 Softplus 看起来像 ReLU 却不穿过零

两者的大正值行为很相近。用 $x=3$ 计算 Softplus：

$$
\mathrm{Softplus}(3)=3+\log(1+e^{-3})\approx3.048587.
$$

而 $x=-3$ 时，$\log(1+e^{-3})\approx0.048587$。在两个输入之间还有差值正好为 3：

$$
\mathrm{Softplus}(x)-\mathrm{Softplus}(-x)=x.
$$

因为 $(1+e^x)/(1+e^{-x})=e^x$。这些式子都能回到同一个问题：希望时间步始终为正时，负分数应该接近零，但没有硬阈值处的突然断开。因此 Qwen 的遗忘路径可以在很小的正时间步与更大的时间步之间平滑变化。

---

### 5.6 把四条曲线放在五个有代表性的点上

只在原点附近看一张曲线，会低估正、负两端怎样回到简单行为。按 $x=-3,-1,0,1,3$ 重新算一遍，注意 Sigmoid 列的数值不能当成最终 SiLU。

| 输入 | Sigmoid | Softplus | SiLU | 精确 GELU |
| ---: | ---: | ---: | ---: | ---: |
| -3 | 0.047426 | 0.048587 | -0.142278 | -0.004050 |
| -1 | 0.268941 | 0.313262 | -0.268941 | -0.158655 |
| 0 | 0.500000 | 0.693147 | 0 | 0 |
| 1 | 0.731059 | 1.313262 | 0.731059 | 0.841345 |
| 3 | 0.952574 | 3.048587 | 2.857722 | 2.995950 |

以第一行为例：$e^{-(-3)}=e^3\approx20.0855$，所以 Sigmoid 开度 $1/(1+20.0855)\approx0.0474$，乘 -3 得 -0.1423。标准正态在 -3 左侧只有约 0.00135 的面积，乘 -3 得 -0.00405。就这个输入，两种激活虽都向零收缩，负响应的保留差很大。

第五行只需要改输入符号。Sigmoid 开度改成先前的 $1-0.047426=0.952574$；SiLU 用 3 乘回去，成 2.857722。正态的通过概率约 $1-0.00135=0.99865$，得到 2.995950。这两行说明“正端接近 $x$”的快慢由具体选择的激活决定。

### 5.7 认真看 Softplus 的「正值」到底如何进入实际权重

令 $a+b_\Delta=-3,0,3$ 并固定衰减速率 $\alpha=1$。三组正时间步约为 $0.048587,0.693147,3.048587$。保留率为 $\exp[-\mathrm{Softplus}(a+b_\Delta)]$，于是分别为约 $0.952574,0.5,0.047426$。注意这个选择的速率 1 有一个代数巧合：

$$
e^{-\log(1+e^x)}=\frac1{1+e^x}=\sigma(-x).
$$

本地模型的速率是各头学习来的 $\exp(A_{\log})$，通常不是 1。此处等价只用来串起 Softplus 与 Sigmoid 从同一批指数权重生成不同物理量的原因：Softplus 输出仍是时间量，$\exp(-\alpha\Delta)$ 才能用作保留比例。

---

## 6. 看曲线的高度、斜率和负值浅谷

![合成输入上 Sigmoid、Softplus、SiLU 与两种 GELU 的曲线](concept.png)

左图 Sigmoid 的高度是权重，也是同一处 Softplus 的斜率。右图显示乘回输入后，两种门在零附近让输出穿过原点。负侧有一段输出位于零下，正侧向恒等线靠近。当比较两条 GELU 曲线时，近似的偏差细到这个尺度下很难分开，真正运行的函数仍以 checkpoint 的模块为准。

## 7. 从硬开关到平滑候选的研究脉络

GELU 的原论文用概率阈值的解释来组织激活函数。SiLU 也曾作为 sigmoid-weighted linear unit 研究，随后作为 Swish 在激活函数搜索中讨论。Qwen 里的用途更加具体：Sigmoid 直接给标量的校正范围，Softplus 让时间步为正，SiLU 与 GELU 给需要传递有符号特征的分支。[GELU](https://arxiv.org/abs/1606.08415) · [SiLU](https://arxiv.org/abs/1702.03118) · [Swish](https://arxiv.org/abs/1710.05941)

### 7.1 小心将研究发现变成通用结论

相关研究用计算和模型实验比较不同激活。公式直接告诉我们的是趋势、范围和导数。比如 SiLU 连续可导，GELU 对近负端的保留量有不同曲线。在某个任务上是否带来更好训练或推理表现，还依赖具体架构与权重。这里的验证目标是确认当前 checkpoint 在指定边界用了哪一个函数，并看它如何进入组合算子。

### 7.2 识别 Qwen 里面三个看起来相似的「门」

当门是 $\sigma(b)$，它在 0 到 1 之间，适合直接表示误差写入比例。GQA 输出处也用 Sigmoid，不过输入是独立投影出来的逐通道分数。SwiGLU 中用的是 $\mathrm{SiLU}(g)$，若 $g=3$，乘数接近 2.858，不再是百分比。DeltaNet 读出用同种 SiLU，仍按值通道作用。四个地方的数学对象连到不同计算边界，只有 Core Operator 的小函数是共享的。

---

### 7.3 为什么 $x\sigma(x)$、$x\Phi(x)$ 在正负两边成对

Sigmoid 与正态 CDF 都满足 $g(-x)=1-g(x)$。令 $f(x)=xg(x)$，就有

$$
f(x)-f(-x)
=xg(x)+xg(-x)=x.
$$

这解释了为什么本章手算中，SiLU(1) 约为 0.731059，SiLU(-1) 约为 -0.268941，两者相差 1。GELU 的对应两项 0.841345 与 -0.158655，也相差 1。tanh 近似用到的多项式是奇函数，所以相同的成对关系也保持。这里可以用作 NumPy 计算的代数检查。

```python
from importlib import import_module
import numpy as np

functions = import_module("04_activations.impl")
xs = np.array([0.0, 0.1, 0.5, 1.0, 3.0])
for f in (functions.silu, functions.gelu, functions.gelu_tanh):
    np.testing.assert_allclose(f(xs) - f(-xs), xs, atol=1e-10)
```

这个性质并不能让两条曲线变成同一个函数。若两个正侧值相差 0.11，那么对应负侧的衰减幅度也不同。通过一对 $\pm1$ 的算例便能同时看出「遵守相同对称关系」与「选择不同概率门」的差别。

---

## 8. Qwen 为什么在不同支路放不同函数

| 函数 | Qwen3.5-0.8B 中的一个入口 | 本次输入形状 |
| --- | --- | --- |
| Sigmoid | 层 0 的 Delta 校正门 $b$ | `[1,41,16]` |
| Softplus | 层 0 的衰减时间步 $a+b_\Delta$ | `[1,41,16]` |
| SiLU | 层 0 的 SwiGLU gate 投影 | `[1,41,3584]` |
| GELU tanh | 视觉 block 0 的 FC1 输出 | `[64,3072]` |
| GELU erf | Patch Merger 的 FC1 输出 | `[16,3072]` |

同一个函数还可能出现于别处，比如 SiLU 也跟在 DeltaNet 的卷积之后。逐元素激活不会改变形状。文本 MLP 的 3584 个数各自执行同一条曲线，token 之间的交流发生在其前面的 mixer。[Delta 门](../06_delta_gates/README.md) · [SwiGLU](../12_swiglu/README.md)

### 在真实 forward 里找落在零附近的一项

从每种激活的参考入口中各选一项接近零的实参。它们出现于不同模块，不是同一份向量分别过五种曲线。

| 真实算子入口 | 输入 | 实际输出 |
| --- | ---: | ---: |
| 文本 SwiGLU 的 SiLU | 约 0 | 0 |
| Delta 校正的 Sigmoid | -0.000866 | 0.499783 |
| Delta 时间步的 Softplus | 0.020700 | 0.703551 |
| 视觉 MLP 的 tanh GELU | 约 0 | 0 |
| Patch Merger 的精确 GELU | 0.000004 | 约 0.000002 |

这些数与第 5 节的零附近期望相符。还可以从各自数组找接近 -1 的输入。文本 SiLU 约给出 -0.268942，视觉 tanh-GELU 约给出 -0.158809。给同量级输入时，输出差异来自公式里的门函数，不需要先假设网络层的其它部分有何变化。

当学习主线进入后面的组合算子时，可用这两条小记忆快速定位：Softplus 的近零输入仍会生成约 $\log 2$ 的时间步。SiLU 的近零输入会让一步逐通道乘法接近零。

### 8.1 为什么从文本层追踪会碰到三次 SiLU

第一次常在层 0 的 Q/K/V 局部卷积之后。输入是每个通道的窗口加权和，输出再拆成 Q/K/V。第二次在 Gated RMSNorm 里，输入 $z$ 不是卷积的结果，而是层输入的一条独立投影，把它变为当前读出的逐通道门。第三次在同一个 block 的 SwiGLU，输入是 `gate_proj` 的中间分数，结果乘的是 `up_proj` 的候选值。

| 位置 | 谁送来 SiLU 输入 | SiLU 结果接到哪一步 |
| --- | --- | --- |
| DeltaNet 局部特征 | 6144 路 depthwise 卷积结果 | 分成 Q、K、V |
| DeltaNet 读出门 | $z$ 的独立投影 | 与归一化读出逐通道相乘 |
| 文本前馈 | `gate_proj` | 与 `up_proj` 相乘，再 down 投影 |

在 PyTorch dump 里仅搜「SiLU 输出」会找到好几份张量。先核对它前后接的模块，才知道哪一份对应当前算例。

---

## 9. 每条公式怎样落在一个 NumPy 函数里

```python
"""04 · Sigmoid、Softplus、SiLU 与 GELU · 一条曲线如何控制一个数。

纯 NumPy 算子与本地 Qwen3.5-0.8B 激活验证。
"""

from math import erf, sqrt

import numpy as np


def sigmoid(x):
    log_denominator = np.logaddexp(0, -x)
    return np.exp(-log_denominator)


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.logaddexp(0, x)


def gelu(x):
    erf_values = np.vectorize(erf, otypes=[float])(x / sqrt(2))
    cdf = 0.5 * (1 + erf_values)
    return (x * cdf).astype(x.dtype)


def gelu_tanh(x):
    polynomial = x + 0.044715 * x**3
    approximate_cdf_twice = 1 + np.tanh(np.sqrt(2 / np.pi) * polynomial)
    return 0.5 * x * approximate_cdf_twice
```

`logaddexp(0, x)` 的定义正是 $\log(e^0+e^x)$，极大正输入时可以稳健地得到接近 $x$ 的答案。Sigmoid 则是 $e^{-{\rm Softplus}(-x)}$，也就不必单独构造可能很大的 $e^{-x}$。Python 标准库的 `erf` 一次计算标量，`np.vectorize` 把它逐元素应用于数组。tanh 近似版在 NumPy 中直接运算。

### 运行与对照

在算子集合根目录运行以下命令。共享校验入口读取本章旁边的 `.npy` 文件，比较每一张输出的形状、最大绝对误差和相对 L2。

```powershell
python -B -m 04_activations.impl
```

参考用例中的完整张量与误差见[逐张量验证报告](../validation.md)。

#### `text_activations`

| 本地文件 | 角色 | 形状 |
| --- | --- | --- |
| [ref_sigmoid.npy](reference/text_activations/ref_sigmoid.npy) | PyTorch 参考输出 | `[1,41,16]` |
| [ref_silu.npy](reference/text_activations/ref_silu.npy) | PyTorch 参考输出 | `[1,41,3584]` |
| [ref_softplus.npy](reference/text_activations/ref_softplus.npy) | PyTorch 参考输出 | `[1,41,16]` |
| [sigmoid.npy](reference/text_activations/sigmoid.npy) | 输入、参数或索引 | `[1,41,16]` |
| [silu.npy](reference/text_activations/silu.npy) | 输入、参数或索引 | `[1,41,3584]` |
| [softplus.npy](reference/text_activations/softplus.npy) | 输入、参数或索引 | `[1,41,16]` |

#### `vision_activations`

| 本地文件 | 角色 | 形状 |
| --- | --- | --- |
| [gelu.npy](reference/vision_activations/gelu.npy) | 输入、参数或索引 | `[16,3072]` |
| [gelu_tanh.npy](reference/vision_activations/gelu_tanh.npy) | 输入、参数或索引 | `[64,3072]` |
| [ref_gelu.npy](reference/vision_activations/ref_gelu.npy) | PyTorch 参考输出 | `[16,3072]` |
| [ref_gelu_tanh.npy](reference/vision_activations/ref_gelu_tanh.npy) | PyTorch 参考输出 | `[64,3072]` |

### 9.1 确认精确式和 tanh 式到底在哪里分开

`gelu` 先把 $x$ 除 $\sqrt2$，对每个标量用标准库 `erf`，转回 CDF 的范围，然后乘原 $x$。`gelu_tanh` 则先计算 $u=x+0.044715x^3$，对 $\sqrt{2/\pi}u$ 取 tanh，最后乘 $0.5x$。这两条的最后一步都保留 $x$ 的符号，差别发生在生成通过比例的曲线。

给某个元素 $x=1$，两者均接近 0.841，但比较时应分别调用与实际子层相同的版本。将两个公式接进真实逐算子验证，就能区分是用了错版函数还是普通 FP32 近似。真实文件已经从视觉 block 的 FC2 输入与 Merger 的 FC2 输入取了两套独立参考。

---

## 10. 检查的是哪一道门

1. **Sigmoid 与 SiLU 输出相混。** 在 $x=0$ 处一个等于 $1/2$，另一个等于 0。
2. **把 Softplus 当成返回概率。** 它可大于 1。作为保留率时，还要经过后续取负和指数。
3. **把两类 GELU 合并成一个 oracle。** 应按实际视觉模块核对 erf 与 tanh 两种输出。
4. **直接对很大的输入求指数。** 数学等价的写法可能有不同的浮点行为，单测可取 $x=\pm100$。

对一条曲线先问「这个输出拿去做什么」，再回来看它的范围和正负号，便能把函数放回正确的模型分支。
