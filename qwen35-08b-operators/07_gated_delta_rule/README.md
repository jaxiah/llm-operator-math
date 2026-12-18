# Gated Delta Rule · 一张记忆表怎样学会改写

## 1. 一条旧记录更正的时候，需要重写什么

实验室早晨说显微镜下午两点可用。午前发来更正，改成四点。现在有人来问，你会先找到「显微镜」的旧记录，再改这条记录。你不会把 4 加在 2 上，写成 6。

如果表格一直存有每次通知的原件，还可以临时翻阅它们，决定选新的还是结合上下文理解。这和全注意力能够逐条访问过去的 K/V 有些相似。但若只允许带走一张大小固定、可以覆盖的表，要先回答两个问题：用什么形式写条目，怎样修改过去的关联。

Gated DeltaNet 的表是一张矩阵。先暂时不管里面有 128 行、128 列。想象它只有两行，一行记显微镜，另一行记离心机。这时查找和修正都容易；困难从两条 key 方向有一点相似时才开始。下面的推导会从这个可手算的对象出发，得到真实模型里看到的 $\lambda,\beta,S$ 和两次读取。读到最后时，试着从这里回到蓝色方块：图像槽先写入了这张表，后面的文字 query 再取自己要用的方向。

---

## 2. 读一张矩阵要先认出哪两个空间

### 2.1 用点积读出一个方向

两个同长列向量 $a,b\in\mathbb R^d$ 的点积是 $a^\top b$。若 $a=(1,0)^\top$，与 $b=(3,5)^\top$ 做点积只取到 3。若 $a=(0,1)^\top$，读到 5。这是取特定方向分量最小的例子。

相似的单位向量点积大，正交时点积为零，方向相反时点积为负。后面解释一次写入为何会影响别的 key 时，决定影响量的正是这个点积。

### 2.2 一张矩阵可以同时读出多个 value 通道

考虑状态矩阵 $S\in\mathbb R^{d_k\times d_v}$。$d_k$ 是 key 通道数，$d_v$ 是 value 通道数。用 key $k\in\mathbb R^{d_k}$ 读它，记为 $S^\top k$。如果 key 有 2 维、value 有 3 维，算式是

$$
\begin{bmatrix}
a & d\\ b & e\\ c & f
\end{bmatrix}
\begin{bmatrix} k_0\\k_1\end{bmatrix}
=
\begin{bmatrix}ak_0+dk_1\\bk_0+ek_1\\ck_0+fk_1\end{bmatrix}.
$$

用 $(1,0)^\top$ 读状态，就会取出第一行的三个值。用 $(0,1)^\top$ 读，就取第二行。一个任意的 key 会按它的方向组合各行。

### 2.3 用外积把误差写进某个方向

设要写进去的校正为 $c\in\mathbb R^{d_v}$，写入方向为 $k\in\mathbb R^{d_k}$。$kc^\top$ 是**外积**，第 $i,j$ 项为 $k_i c_j$。给定 $k=(1,0)^\top$，$c=(2,3)^\top$，有

$$
kc^\top=
\begin{bmatrix}1\\0\end{bmatrix}\begin{bmatrix}2&3\end{bmatrix}
=
\begin{bmatrix}2&3\\0&0\end{bmatrix}.
$$

把它加给 $S$，只改第一行。给定 $k=(3/5,4/5)^\top$，两行都会改，但每行改动的向量都是同一份 $c$ 的倍数，所以矩阵的秩至多为一。稍后会用这个性质区分「整张表的遗忘」和「沿一个方向的校正」。

---

## 3. 从逐条积累到一张可改写的记忆

### 3.1 从逐条读取推到矩阵读取

想象一个简化的注意力。它给第 $i$ 条 value $v_i$ 的分数是 $q^\top k_i$，其中 $q$ 是当前查询，$k_i$ 是第 $i$ 条记录的 key。在这里暂用原始点积当权重。取到的向量为

$$
o(q)=\sum_{i=1}^t v_i(k_i^\top q).
$$

现在看每个加数。括号里的 $k_i^\top q$ 是标量，可以把左侧的向量先和 $k_i^\top$ 组成矩阵。

$$
v_i(k_i^\top q)=(v_i k_i^\top)q=(k_i v_i^\top)^\top q.
$$

所有项的查询 $q$ 相同，可以放到求和之外。

$$
o(q)=\left(\sum_{i=1}^t k_i v_i^\top\right)^\top q.
$$

括号里包含所有过去的关联，只需要保留一张形状为 $d_k\times d_v$ 的矩阵。这为线性注意力的递归实现提供了出发点。普通 GQA 在点积后对整个可见前缀做 softmax，分数的归一化还依赖当前查询，以上等式用的是原始点积加权。[Transformers are RNNs](https://arxiv.org/abs/2006.16236)

### 3.2 加起来为什么会出问题

用二维 key 和一维 value 手算。假设一个方向 $k=(1,0)^\top$ 已经记成 2，即 $S=(2,0)^\top$。下一条记录有相同 key，目标值变成 0。

| 写入方式 | 增量 | 得到的 $S$ | 回读同一 key |
| --- | --- | --- | --- |
| 累加新 value | $k\cdot 0=(0,0)^\top$ | $(2,0)^\top$ | $2$ |
| 计算目标与当前预测的差，再写入 | $k\cdot(0-2)=(-2,0)^\top$ | $(0,0)^\top$ | $0$ |

第一行即便看到了新记录，也没有减少原来的回读。第二行先问「现在取出来是多少」，再沿原方向写修正。我们可以把现有矩阵当成一个很小的预测器，把本步 key/value 当成它收到的一个纠正样本。

---

### 3.3 先问「读什么」，再问「要存多少」

从一条记录 $k_1=(1,0)^\top,v_1=(2,6)^\top$ 开始。希望查询 $q=(q_0,q_1)^\top$ 读到 $q_0(2,6)^\top$，因为 $k_1^\top q=q_0$。要用一张矩阵实现它，直接写

$$
S^{(1)}=
\begin{bmatrix}2&6\\0&0\end{bmatrix}.
$$

于是 $(S^{(1)})^\top q=(2q_0,6q_0)^\top$，任何 $q_1$ 都不会改变读取。如果记录改成 $k_2=(0,1)^\top,v_2=(-2,4)^\top$，就有另一张贡献矩阵

$$
S^{(2)}=
\begin{bmatrix}0&0\\-2&4\end{bmatrix}.
$$

现在希望合成两个条目。查 $q=(0.25,0.75)^\top$ 时，逐条算得到

$$
(0.25)(2,6)^\top+(0.75)(-2,4)^\top=(-1,4.5)^\top.
$$

改用合并矩阵

$$
S=S^{(1)}+S^{(2)}
=\begin{bmatrix}2&6\\-2&4\end{bmatrix},
$$

读它得到 $S^\top q=(-1,4.5)^\top$。给其他 query 也成立，因为两条记录影响不同坐标，矩阵运算的线性把贡献合到了一个对象里。这说明「固定状态」已经有一个可直接计算的形式。下一节的误差规则会改变构造这张矩阵的方法。

### 3.4 什么时候可以把一行当成一条完整记录

上面两把 key 恰好正交，所以行和记录身份直接对应。现在取一把 $k=(1/\sqrt2,1/\sqrt2)^\top$。它能同时读到两行，不需要再给这条新 key 开一行。保存状态的总单元数仍是四个数。问题随之出现：若读出来的结果不符合从当前 token 得到的新 value，应把哪个格子写到多少？正交只在玩具中容易人为安排；真实 key 是模型投影和局部卷积后的向量。因此下一节把事故处理成一条适用于任意方向的矩阵更新，而不依赖「找到某个整行编号」。

---

## 4. 先问旧预测，再算这次要写的差

### 4.1 先选一个目标函数

在时间 $t$，当前 key 为 $k_t$，它对应的目标 value 为 $v_t$。假设当前可用的矩阵记为 $S$，那么预测是 $p=S^\top k_t$。定义平方误差

$$
L(S)=\tfrac12\|S^\top k_t-v_t\|_2^2
=\tfrac12\sum_{j=1}^{d_v}\left(\sum_{r=1}^{d_k}S_{rj}k_{t,r}-v_{t,j}\right)^2.
$$

系数 $\tfrac12$ 用来抵消求导时的 2。要求某个格子 $S_{ij}$ 的梯度时，先找到包含它的预测分量。它只出现在第 $j$ 个 value 通道里，且这一项对它求导为 $k_{t,i}$。

$$
\frac{\partial L}{\partial S_{ij}}
=(p_j-v_{t,j})k_{t,i}.
$$

把所有格子的结果摆在一起，得到

$$
\nabla_S L = k_t(p-v_t)^\top.
$$

沿负梯度走一步，更新量就带上了 $v_t-p$。这解释了为什么代码里先从 value 减预测，再和 key 组成外积。这里的梯度推导是在说明推理时的状态公式。网络的投影权重在这次推理中固定，随 token 改动的是当前序列的 $S$。

### 4.2 保留门先决定从哪张表开始

到第 $t$ 步时，模型手里已有 $S_{t-1}$。它还得到一个对数保留率 $g_t$ 和校正系数 $\beta_t$。令 $\lambda_t=e^{g_t}$，当前模型中 $\lambda_t$ 和 $\beta_t$ 都位于 0 与 1 之间。先整体缩放旧表

$$
\bar S_t=\lambda_t S_{t-1}.
$$

旧矩阵的每个格子都乘同一个系数。若上一状态某个方向能读到 $a$，衰减后它读到 $\lambda_t a$。因此保留门在所有方向上同时起作用，校正门随后才决定这一条关联写多大。[DeltaNet 的两种门](../06_delta_gates/README.md)

### 4.3 在衰减后的状态上做误差校正

先读取衰减后的表，再写校正。

$$
p_t=\bar S_t^\top k_t,\qquad e_t=v_t-p_t.
$$

按 $\beta_t$ 走一步。定义 $c_t=\beta_t e_t$ 为实际要写的 value 校正，更新矩阵为

$$
S_t=\bar S_t+k_t c_t^\top.
$$

「先衰减，再预测」在数值上有明确后果。如果旧预测是 4，保留率为 $\frac12$，目标为 5，误差是 $5-2=3$。提前用旧状态算误差会得到 1，导致校正幅度不同。

### 4.4 当前 query 读更新后的表

现在才轮到 $\tilde q_t$，即用于读出的归一化并缩放过的 query。

$$
o_t=S_t^\top \tilde q_t.
$$

同一个时间步既出现 key 读取，又出现 query 读取。第一次读 $\bar S_t^\top k_t$，目的是算写入误差，第二次读 $S_t^\top\tilde q_t$，目的是给当前 token 返回结果。这个顺序允许当前 token 读取自己的信息，同时保持因果性。状态只来自 $t$ 及以前的位置。

### 4.5 用同一把 key 回读，为什么是一次插值

直接把更新式左乘回读所需的 $k_t$。

$$
S_t^\top k_t
=p_t+\beta_t(v_t-p_t)(k_t^\top k_t).
$$

如果 $k_t$ 精确单位化，$k_t^\top k_t=1$，便可以改写成

$$
S_t^\top k_t=(1-\beta_t)p_t+\beta_t v_t.
$$

这就是「校正一半」的来历。$\beta_t=0.5$ 时，新回读落在衰减后的旧预测和目标的中点。真实实现用 $\sqrt{\sum k_i^2+\epsilon}$ 归一化，$k_t^\top k_t$ 通常很接近 1。长度极小的 key 是一个值得记住的例外，此时这一方向写得更弱。

---

### 4.6 亲手算一格的变化，确认梯度符号与轴

考虑

$$
S=\begin{bmatrix}1&3\\2&4\end{bmatrix},\qquad
k=(3/5,4/5)^\top,\qquad v=(4,0)^\top.
$$

当前预测是 $p=(0.6+1.6,1.8+3.2)^\top=(2.2,5)^\top$。误差 $e=v-p=(1.8,-5)^\top$。现只改第 0 行第 1 列 $S_{0,1}$ 一点，比如加 $h$。第二个预测分量增加 $0.6h$，第一个预测仍为 2.2。新的损失相对旧损失的变化是

$$
\tfrac12\big[(5+0.6h)^2-5^2\big]
=3h+0.18h^2.
$$

除以 $h$ 并令它趋于 0，可见这一格的导数为 3。若当前的 $\beta=1/2$，此格应顺着负梯度改 $-1.5$。外积公式给的同一格是 $k_0\beta e_1=0.6\cdot0.5\cdot(-5)=-1.5$。第一个 value 通道的误差为正，第二个为负，正好提供一个能查符号的例子。

写出整张校正矩阵：

$$
k(\beta e)^\top
=\begin{bmatrix}0.6\\0.8\end{bmatrix}\begin{bmatrix}0.9&-2.5\end{bmatrix}
=\begin{bmatrix}0.54&-1.5\\0.72&-2.0\end{bmatrix}.
$$

取 $\lambda=1$ 时，新状态为 $\begin{bmatrix}1.54&1.5\\2.72&2\end{bmatrix}$。用同一把 key 回读第一项是 $0.6\cdot1.54+0.8\cdot2.72=3.1$，第二项是 $0.6\cdot1.5+0.8\cdot2=2.5$。它们分别从旧的 $2.2,5$ 走到了目标 $4,0$ 的中点。这个计算把「误差校正」和「两个行都会受影响」摆在同一张矩阵上。

### 4.7 固定另一把查询，看它为何感受到改动

若现在用 $q=(0,1)^\top$ 回读，就读到第二行 $(2.72,2)$。原值为 $(2,4)$，改动为 $(0.72,-2)$。而 $q^\top k=0.8$，把校正向量 $(0.9,-2.5)$ 乘 0.8，正好等于观察到的改动。这比把状态理解成一堆互不相干的记录更贴合实际。在高维里，新的 key 往往与多个原有方向都有些重叠。

接下来继续用正交 key 手算三步，好看清全局衰减与定向修订的顺序。算完以后可以回到这张非正交表，检查同一规则在另一种方向布局下怎样作用。

---

## 5. 观察三个 token 如何改变同一张表

### 5.1 约定输入

选一头，$d_k=d_v=2$。两把单位 key 是 $A=(1,0)^\top$ 和 $B=(0,1)^\top$。前两步的 $\lambda=1$ 是便于手算的理想边界。下表列的是**进入递推前已归一化的 key** 和用于读取的 **缩放后** query。

| $t$ | $k_t$ | $v_t$ | $\lambda_t$ | $\beta_t$ | $\tilde q_t$ |
| --- | --- | --- | ---: | ---: | --- |
| 1 | $A$ | $(2,6)^\top$ | 1 | $1/2$ | $A/\sqrt2$ |
| 2 | $B$ | $(-2,4)^\top$ | 1 | 1 | $B/\sqrt2$ |
| 3 | $A$ | $(3,5)^\top$ | $1/2$ | $1/2$ | $(1/2,1/2)^\top$ |

第三步的 query 可以由原始 $q=(1,1)^\top$ 得到，先除以长度 $\sqrt2$，再除以头宽的平方根 $\sqrt2$。

### 5.2 第一步，空表也先走回读

$S_0=0$，所以衰减后还是零矩阵。用 $A$ 回读得到 $(0,0)^\top$。

$$
p_1=(0,0)^\top,\quad e_1=(2,6)^\top,\quad c_1=(1,3)^\top.
$$

外积只会填进第一行。

$$
S_1=\begin{bmatrix}0&0\\0&0\end{bmatrix}
+\begin{bmatrix}1\\0\end{bmatrix}\begin{bmatrix}1&3\end{bmatrix}
=\begin{bmatrix}1&3\\0&0\end{bmatrix}.
$$

当前 query 也是 $A$ 方向，故 $o_1=(1,3)^\top/\sqrt2$。如果现在回读 $B$，它仍然得到零值。

### 5.3 第二步，写入一把正交的 key

保留率 1，衰减前后相同。$B$ 取第二行，因此预测为零。取 $\beta_2=1$，把误差完整写入第二行。

$$
p_2=(0,0)^\top,\quad e_2=c_2=(-2,4)^\top,
$$

$$
S_2=\begin{bmatrix}1&3\\0&0\end{bmatrix}
+\begin{bmatrix}0\\1\end{bmatrix}\begin{bmatrix}-2&4\end{bmatrix}
=\begin{bmatrix}1&3\\-2&4\end{bmatrix}.
$$

读出 $o_2=(-2,4)^\top/\sqrt2$。这一步修改的是 $B$ 的方向，旧的 $A$ 关联仍回读 $(1,3)^\top$。

### 5.4 第三步，先让两条关联都衰减，再改其中一条

保留率为 $1/2$，两行都先减半。

$$
\bar S_3=
\begin{bmatrix}0.5&1.5\\-1&2\end{bmatrix}.
$$

新的 key 仍为 $A$，取回 $(0.5,1.5)^\top$。目标变成 $(3,5)^\top$。逐 value 通道把差算出来。

$$
e_3=(3-0.5,5-1.5)^\top=(2.5,3.5)^\top,\qquad
c_3=(1.25,1.75)^\top.
$$

因此校正外积为 $\begin{bmatrix}1.25&1.75\\0&0\end{bmatrix}$，新状态为

$$
S_3=
\begin{bmatrix}0.5+1.25&1.5+1.75\\-1+0&2+0\end{bmatrix}
=\begin{bmatrix}1.75&3.25\\-1&2\end{bmatrix}.
$$

此时 query $(1/2,1/2)^\top$ 同时沿两个方向读。

$$
o_3=\tfrac12(1.75,3.25)^\top+\tfrac12(-1,2)^\top
=(0.375,2.625)^\top.
$$

![同一道手算里的三张矩阵，左图整体衰减，中图只沿 A 写入，右图相加](concept.png)

左图并没有丢掉 $B$ 的一行，只把它一起缩小。中图的第二行是零，因为写入方向 $A$ 与 $B$ 正交。右图第二行仍等于左图第二行。三幅图共用色标，可以直接比较每个格子的变化。

### 5.5 当两把 key 共享方向会怎样

保持手算的 $S_3$。现在设某步写入 key $k=(3/5,4/5)^\top$，写入量 $c=(1,-2)^\top$，此处只观察它产生的外积增量。

$$
kc^\top=
\begin{bmatrix}0.6&-1.2\\0.8&-1.6\end{bmatrix}.
$$

用 $A$ 回读时感受到第一行的变化，用 $B$ 回读时感受到第二行的变化。新 key 与两个坐标轴都不正交，两条旧关联都会受影响。这个现象在后面看真实的 128 维矩阵时仍然成立。

---

## 6. 一次写入会影响哪些别的查询

用一个任意查询 $u$ 去读更新后的状态，把旧状态项与新写入项展开。

$$
S_t^\top u=\bar S_t^\top u+c_t(k_t^\top u).
$$

左侧是最终读出。右侧第一项来自衰减旧记忆，第二项是本次写入通过查询方向留下的影响。括号是标量，所以一个读出方向可以把这份改动完整取走、部分取走、变成负贡献，或者完全看不到它。

| 查询方向 $u$ | 编入读出的新校正 |
| --- | --- |
| $u=k_t$，且 $k_t$ 为单位向量 | 完整的 $c_t$ |
| $u\perp k_t$ | $0$ |
| $u=-k_t$，且 $k_t$ 为单位向量 | $-c_t$ |
| 与单位 key 的夹角为 $60^\circ$ | $0.5c_t$ |

还可以把写入对旧状态的作用整个展开。将 $p_t^\top = k_t^\top\bar S_t$ 代入更新式，有

$$
S_t=(I-\beta_t k_t k_t^\top)\bar S_t+\beta_t k_t v_t^\top.
$$

$I$ 是 key 空间上的单位矩阵。沿单位 $k_t$ 方向，括号中的矩阵把旧成分乘 $1-\beta_t$。在与该 key 正交的方向，它保留衰减后的旧成分。这个写法和前面的误差回写是同一条等式。前者更容易看出沿方向的作用，后者更方便写代码。

---

### 6.1 把整个更新看成一个依赖 token 的状态变换

因为 $\bar S_t=\lambda_t S_{t-1}$，可以重新排成

$$
S_t =
\underbrace{\lambda_t(I-\beta_t k_t k_t^\top)}_{A_t}
S_{t-1}
+\underbrace{\beta_t k_t v_t^\top}_{B_t}.
$$

这里 $A_t$ 在 key 空间上变换旧矩阵的行方向，形状为 $d_k\times d_k$。$B_t$ 和状态本身同形状，有 $d_v$ 个 value 列。这个式子与前面的逐误差写法等价。下标 $t$ 提醒我们，每一条 token 的 key、value、门都不同，$A_t,B_t$ 不是所有时间通用的一组固定参数。

若 $k_t$ 是单位向量，沿它的方向，$A_t$ 的乘数是 $\lambda_t(1-\beta_t)$。与 $k_t$ 正交的方向，乘数为 $\lambda_t$。可以把这个区分用在两条行为上：衰减门对各方向共同起作用，校正门多改变被当前 key 触及的旧关联。

### 6.2 两步一起展开，为什么顺序颠倒会不一样

逐步代入有

$$
S_2=A_2(A_1 S_0+B_1)+B_2
=A_2A_1S_0+A_2B_1+B_2.
$$

第一步的写入 $B_1$ 后来还会被第二步的矩阵 $A_2$ 变换。第二步自己的写入 $B_2$ 到这里还没有被后面的 token 处理。调换顺序时旧录入会受到另一份 $A$ 的作用，刚写入的也变了。这说明各个 token 并非只往一个累加器里扔彼此独立的外积。

一个具体例子可只用同一把单位 key $k=A$，保留率都为 1，写入系数都为 $1/2$。设两个 value 标量分别为 2 和 6。按 2→6 的顺序，读出先是 1，再变成 $1+\frac12(6-1)=3.5$。按 6→2 的顺序，读出先是 3，再变成 $3+\frac12(2-3)=2.5$。虽然向量和门都短，这个结果已经展示了时间顺序的重要性。

### 6.3 四个有帮助的边界情形

| 条件 | 从公式推出的状态 | 检查什么 |
| --- | --- | --- |
| $\beta_t=0,\lambda_t=1$ | $S_t=S_{t-1}$ | 当前 value 不改状态，query 仍从旧状态读 |
| $\beta_t=0,\lambda_t<1$ | $S_t=\lambda_t S_{t-1}$ | 无校正仍可以遗忘 |
| $\lambda_t=0$ | $S_t=\beta_t k_t v_t^\top$ | 当前步只保留本次写入 |
| $\tilde q_t=0$ | $o_t=0$，状态还按更新式变化 | 读出和写入各有输入 |

模型里 Sigmoid 和指数门的数学范围通常不取边界。用这些精确边界作为合成测试，有助于快速知道一个参数作用在哪个步骤。

### 6.4 为什么这类形态仍可处理整段序列

从公式看，前一个状态要传给后一个状态。可以把相邻位置的状态变换看作一个组合。若步骤一为 $S\mapsto AS+B$，步骤二为 $S\mapsto CS+D$，二者组成 $S\mapsto(CA)S+(CB+D)$。这个组合解释了如何在整段输入中组织同一数学递推，也解释了为什么运行出的每步结果仍与因果顺序一致。实际的 chunk 内核还有专门的重排和实现策略。这里的 NumPy 选择沿时间逐项展开来对照状态与读出。

### 6.5 将一段 prefill 切成两段，状态为什么足够接回去

递推的接口实质上是「给我上一时刻的矩阵，加一组新 token 的投影和门，我返回这组 token 的读出与最后状态」。若从 $S_0$ 依次处理 3 步，得到 $(o_1,o_2,o_3,S_3)$。现在改为先做 2 步，再用 $S_2$ 做第 3 步。前两步的输入、旧状态与当前方程都一样，于是 $S_2$ 相同。第三步看到的 $q_3,k_3,v_3,g_3,\beta_3$ 也相同，所以会得到相同的 $o_3,S_3$。

这条论证可以按归纳写。若两个执行方式在第 $t-1$ 步结束时状态相同，且当前的五份输入相同，则 $\lambda_t S_{t-1}$ 相同、回读值相同、误差相同，最后整步返回相同的状态和输出。由 $S_0=0$ 开始便能逐步走遍整段。实际浮点中不同算法的求和次序可能不同。是否可以接受这些差异，要对状态和读出共同做数值对照。

用一个头、一个 batch、二维 key 和二维 value，将前面第 5 节的玩具例子送进真实 NumPy 核心。因为该函数自己负责 Q/K 归一化，我们这次输入未缩放的 query。第一步与第二步的 raw Q 是 A、B，第三步原始 Q 各分量同为 1。

```python
from importlib import import_module
import numpy as np

rule = import_module("07_gated_delta_rule.impl").gated_delta_rule
q = np.array([[[[1., 0.]], [[0., 1.]], [[1., 1.]]]])
k = np.array([[[[1., 0.]], [[0., 1.]], [[1., 0.]]]])
v = np.array([[[[2., 6.]], [[-2., 4.]], [[3., 5.]]]])
g = np.log(np.array([[[1.], [1.], [0.5]]]))
beta = np.array([[[0.5], [1.0], [0.5]]])

whole, last = rule(q, k, v, g, beta)
front, prefix = rule(q[:, :2], k[:, :2], v[:, :2], g[:, :2], beta[:, :2])
tail, resumed = rule(q[:, 2:], k[:, 2:], v[:, 2:], g[:, 2:], beta[:, 2:], prefix)
np.testing.assert_allclose(whole, np.concatenate((front, tail), axis=1))
np.testing.assert_allclose(last, resumed)
np.testing.assert_allclose(last[0, 0], [[1.75, 3.25], [-1., 2.]], atol=1e-5)
```

第一个断言校验每一步输出。第二个断言校验后一时间点的初始条件仍精确对齐。最后用 $\epsilon=10^{-6}$ 带来的小差异，连接手算里的理想单位向量。随后在真实层级的验证中，原始输入还需要额外保存短卷积历史，因为 core 的 Q/K/V 不是原始 token 投影一生成就可使用的。

### 6.6 一个复现常见疑问的对照：为什么还保留卷积状态

假设你前后两种执行方式都保留了 $S_2$。如果第三步的 Q/K/V 从离线 prefill 的正确窗口生成，它能接上。若第三步是重新从层输入做局部卷积，却忘了带历史，窗口会被错误地设成 $[0,0,0,x_3]$。这样即使 $S_2$ 完全一致，$k_3$ 和 $v_3$ 已经变了，后面的等价也不成立。

这件事不能靠验证一张最终矩阵猜出来。可按次序核对：先比对卷积前的历史内容，再核对当前卷积后的 Q/K/V，再检查 $\lambda,\beta$ 和状态。真实采集在第 05 章直接提供单步卷积的历史和输出，在第 07 章则提供递推另一个边界的初始状态。两章的参考文件是在同一个 decode 步从不同边界截取的。

---

## 7. 为什么把遗忘和改写交给两个门

2020 年的线性 Transformer 工作展示了在适当的注意力形式下，把历史压进递归状态的可能性。2021 年，Schlag、Irie 和 Schmidhuber 从 fast weights 的视角讨论了这类状态，用 delta rule 增加根据误差更新关联的能力。Gated Delta Networks 再把内容决定的衰减与定向误差更新结合。这里的「快权重」指随序列改变、充当临时映射的矩阵，训练好的投影层参数属于另一组量。[线性 Transformer](https://arxiv.org/abs/2006.16236) · [Fast Weight Programmers](https://arxiv.org/abs/2102.11174) · [Gated Delta Networks](https://arxiv.org/abs/2412.06464)

这份设计用固定的矩阵容量保存上下文。对于同一头宽和头数，每多一个 token，便多做一次同样规模的矩阵缩放、回读、外积和读取。存储形状按 $d_kd_v$ 决定。多个接近的 key 会共享方向，因此修改一条关联可能干扰另一条。保留的又是一个数据相关的映射，序列旧位置没有作为可逐条重新打分的记录进入这张缓存。

Qwen3.5-0.8B 每三个 DeltaNet block 放一个门控全注意力 block。一个给每个位置一个可以持续改写的状态，另一个保留逐位置 K/V 供直接读取。对于本次只有 41 个 prompt token 的样本，DeltaNet 单层的矩阵状态甚至比单层 GQA 的 K/V 大。固定尺寸描述的是随长度增长的规律，实际大小还取决于头数、头宽、序列长度和精度。[模型卡](https://huggingface.co/Qwen/Qwen3.5-0.8B) · [两种缓存的对照](../inference-walkthrough.md)

---

## 8. 顺着真实的第 0 层走到首步 decode

### 8.1 用一个实际文本层对坐标

第 0 层 mixer 接到 RMSNorm 后的 `[1,41,1024]`。投影产生 6144 路 QKV 通道，卷积沿时间做，随后拆成三份，每份的最后一轴为 $16\times128=2048$。每个 token 的查询、key 和 value 都各有 16 个头。第 0 层与第 1 层的状态是各自独立的矩阵。

| 量 | prefill 实际形状 | 首步 decode | 轴的含义 |
| --- | --- | --- | --- |
| 原始 Q、K、V 各一份 | `[1,41,16,128]` | `[1,1,16,128]` | batch、时间、头、头内通道 |
| $g,\beta$ 各一份 | `[1,41,16]` | `[1,1,16]` | 每 token 每头一个标量 |
| $S$ | `[1,16,128,128]` | `[1,16,128,128]` | batch、头、key 通道、value 通道 |
| $o$ | `[1,41,16,128]` | `[1,1,16,128]` | 所有时间步的逐头读出 |
| 另存的卷积历史 | `[1,6144,4]` | `[1,6144,4]` | 原始投影的最近四个时间槽 |

Q 和 K 分别逐头归一化。若原始的一个 Q 头为 $q_t$，用于读取的是

$$
\tilde q_t=\frac{q_t}{\sqrt{\sum_i q_{t,i}^2+10^{-6}}\,\sqrt{128}}.
$$

K 也除以对应的 L2 长度，但没有这里最后的 $\sqrt{128}$ 因子。状态写入用归一化后的 K。读取之后的 Gated RMSNorm 和输出投影在状态更新之后工作，负责把 16 个 value 头送回 1024 维 residual stream。[因果卷积](../05_causal_conv1d/README.md) · [Gated RMSNorm](../08_gated_rmsnorm/README.md)

### 8.2 把手算里的三个步骤认到真实状态图上

蓝色方块图和文字一共被排成 41 个 prompt token。首次 prefill 的 NumPy 递推从零状态开始。真实 Transformers 参考走分块路径，保存它的所有读出和第一步 decode 前的最终状态。生成 ` blue` 后把它送回模型。此时第 0 层继承刚才的状态，再走一次单 token 递推。

下面保留原来的真实状态图，展示首步 decode 中头 13 的矩阵切片。dump 中该头的 $g\approx-1.69951$，因此 $\lambda\approx0.182773$，$\beta\approx0.654912$。如果把这个头的旧状态展平成向量，其 L2 长度约为 $1.0010$。整体衰减之后约为 $0.1830$。写入校正后长度约为 $1.3090$。旧状态被大幅收缩之后，新的外积仍能把部分格子写大。这同手算中「全体一起缩小，随后改一个方向」的顺序一致。

![实际 decode 中头 13 的衰减状态、秩一修正和新状态切片](figure.png)

---

### 8.3 将模型参数、输入激活与缓存分成三类

| 来自哪里 | 代表项 | 下一次处理其他问题时 |
| --- | --- | --- |
| checkpoint | QKV 投影、卷积核、输出投影 | 值固定，被各个请求共用 |
| 当前输入和该层计算 | $q_t,k_t,v_t,g_t,\beta_t,z_t$ | 随当前 token 和该层上下文重新计算 |
| 当前请求的上一时刻 | $S_{t-1}$、因果卷积的短历史 | 供这一层继续处理该请求，新的请求从新缓存开始 |

手算里的梯度只用于推导第 3 类量怎样变化。模型在推理时读取第 1 类权重而没有用新请求重新训练权重。第 2 类量会在每层重算，既决定记录被怎么写，也决定从历史里拿回什么。

### 8.4 一次 decode 的“矩阵状态”和“K/V 记录”以什么速率增长

取 FP32、batch 为 1。DeltaNet 的状态 $16\times128\times128$ 个浮点数，共 $1,048,576$ 字节。其卷积缓存 $6144\times4$ 个浮点数，另外 $98,304$ 字节。对单个 GQA 层，头数 2，头宽 256，K 与 V 各一份，因此每个历史槽增加 $2\cdot2\cdot256\cdot4=4,096$ 字节。41 个槽时 $167,936$ 字节，42 个槽时 $172,032$ 字节。状态的固定形状和 41-token 样本缓存大小描述的是不同视角。

把两类层放在同一个模型后，每层只读自己的这些缓存，整个模型的缓存不随长度增长这一说法并不适用。全注意力层仍可以保留逐个位置的 key/value。

### 8.5 用实际数组定位输入的时间顺序

Prefill 结束后的 `prefill/ref_state.npy` 与 `decode/initial_state.npy` 是同一时刻的值。将后者、`decode/g.npy` 和 `decode/beta.npy` 送进规则，更新恰好一次。若拿了 `decode/ref_state.npy` 当初始值，会把当前 token 更新两次。为避免捕获时指向会被修改的缓存对象，采集时在更新前复制了初始状态。

关于卷积，首步 decode 的历史来自卷积前 QKV 投影最后四个位置，不能从本章 `v.npy` 倒推那些历史。本章 core 边界已经截在卷积和分头之后。整层重放才会重新计算卷积与两类缓存。

### 8.6 手算之后，在真实矩阵挑四列观察

取首步 decode、第 0 层、头 13。先将采到的 key 规范化，再用 $\lambda\approx0.182773$ 乘旧矩阵。下面从 128 个 value 通道中只显示前四个，点积和外积仍使用完整头。它们不是「key 的前四个通道」，表格列的是另一条轴。

| value 通道 | 目标 $v$ | 衰减状态回读 $p$ | $\beta(v-p)$ | 更新后 query 读出 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.001949 | -0.000399 | 0.001537 | 0.000028 |
| 1 | 0.008052 | 0.000530 | 0.004926 | 0.000029 |
| 2 | -0.039544 | 0.000385 | -0.026150 | -0.000221 |
| 3 | -0.087832 | -0.003091 | -0.055498 | -0.000515 |

比如第 2 列的状态先回读出正的 $0.000385$，而目标为负，所以误差为约 $-0.039929$，再乘 $\beta\approx0.654912$ 成为约 $-0.026150$。如何改变这一整列由 128 个 key 分量共同决定。例如 key 第 0 分量约 $0.042743$，该次写入对矩阵的 $(0,2)$ 格添加约 $-0.001118$。最后的 query 读出还要将更新后的 128 行沿另一方向再次合成，故表中最后一列不等于前面的校正量。

为了对齐心中「我现在读的是哪一个量」，可以用 `decode/initial_state.npy` 取该头的 $128\times128$，验证在乘 $\lambda$ 前后矩阵范数发生的变化，再沿某列跑完整的点积。真值数组的 4 位以下误差同时受到四舍五入和 FP32 运算顺序影响。比对程序使用全精度保存的数组。

### 8.7 大矩阵有一个容易误算的维度：16 个头都独立递推

在本次 prefill 中，`q.npy[0,t]` 是 `[16,128]`，`initial_state.npy[0]` 是 `[16,128,128]`。固定 $h=13$ 后，用 $k_{t,13}$ 去读 $S_{13}$。同一 token 的头 0 也有自己的 $k,S,g,\beta$，不会乘到第 13 头的格子。头之间通过输入投影看到同一个 residual 行。真正跨头重新组合是在读出拼起来之后的输出投影。

如果误把 key 整成 `[2048]`，并用一个 `[2048,2048]` 的状态，非对角的子矩阵就允许某一头写影响另一个头的块，同时状态元素数也会由 $16\cdot128^2=262144$ 变成 $2048^2=4194304$。两种结果有 16 倍差异，语义也已经改成了另一类模型。实际代码保留独立的 H 轴，使每头在自己的二维 key/value 表中运算。

从实际维度还能解释代码里为什么连续两次用 `axis=-2`。对 `[B,H,Dk,Dv]` 的乘积，倒数第二轴是 key 通道；把它归约才能留下 value 向量。换成 `axis=-1` 在 toy 的 $D_k=2,D_v=3$ 时立刻给出错误长度。实际两条轴恰好都是 128，因此玩具的不方形状态测试仍然值得保留。

---

## 9. 把两次读取和一次写入逐句翻成 NumPy

数学用列向量排版，NumPy 用最后一轴存成员。代码在需要的位置主动加长度为 1 的轴，让读和写可以分别看成乘法后按 key 轴求和，以及构造外积。

```python
"""07 · Gated Delta Rule。先衰减状态，再写预测误差，用新状态读出。

纯 NumPy 实现。用 Qwen3.5-0.8B 的 prefill 与首步 decode 验证。
"""

from importlib import import_module

import numpy as np

gated_norm = import_module("08_gated_rmsnorm.impl").gated_rms_norm
linear = import_module("02_linear.impl").linear
causal_conv = import_module("05_causal_conv1d.impl").causal_conv
delta_gates = import_module("06_delta_gates.impl").delta_gates


def l2_normalize(x, eps=1e-6):
    squared_length = np.sum(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(squared_length + eps)


def gated_delta_step(state, q, k, v, g, beta):
    """更新一个位置。q 已归一化且缩放，k 已归一化；g 是对数保留率。"""
    # state [B,H,Dk,Dv]；retain [B,H,1,1]。
    retain = np.exp(g)[..., None, None]
    decayed = state * retain

    # key_col [B,H,Dk,1]；沿 key 轴加和，得到 [B,H,Dv]。
    key_col = k[..., :, None]
    predicted_value = np.sum(decayed * key_col, axis=-2)
    error = v - predicted_value
    correction = beta[..., None] * error

    # 外积 [B,H,Dk,1] × [B,H,1,Dv]，每头更新整张矩阵。
    updated = decayed + key_col * correction[..., None, :]
    query_col = q[..., :, None]
    readout = np.sum(updated * query_col, axis=-2)
    return readout, updated


def gated_delta_rule(q, k, v, g, beta, initial_state=None):
    """沿 T 依次走过 Q/K/V；返回所有 readout 和最后一份状态。"""
    batch, tokens, heads, key_dim = k.shape
    value_dim = v.shape[-1]
    q = l2_normalize(q) / np.sqrt(q.shape[-1])
    k = l2_normalize(k)
    if initial_state is None:
        state = np.zeros((batch, heads, key_dim, value_dim), dtype=v.dtype)
    else:
        state = initial_state.copy()
    output = np.empty_like(v)
    for t in range(tokens):
        output[:, t], state = gated_delta_step(
            state, q[:, t], k[:, t], v[:, t], g[:, t], beta[:, t],
        )
    return output, state


def delta_mixer(x, weights, history=None, initial_state=None):
    """0.8B 的完整 DeltaNet mixer，x 已经过 decoder 的输入 RMSNorm。"""
    shape = (*x.shape[:2], 16, 128)
    qkv = linear(x, weights["in_proj_qkv.weight"]).swapaxes(1, 2)
    kernel = weights["conv1d.weight"][:, 0]
    convolved = causal_conv(qkv, kernel, history).swapaxes(1, 2)
    q, k, v = (part.reshape(shape) for part in np.split(convolved, 3, axis=-1))
    a = linear(x, weights["in_proj_a.weight"])
    b = linear(x, weights["in_proj_b.weight"])
    beta, g = delta_gates(a, b, weights["A_log"], weights["dt_bias"])
    readout, state = gated_delta_rule(q, k, v, g, beta, initial_state)
    z = linear(x, weights["in_proj_z.weight"]).reshape(shape)
    gated = gated_norm(readout, z, weights["norm.weight"])
    projected = linear(gated.reshape(*x.shape[:2], -1), weights["out_proj.weight"])
    width = kernel.shape[-1]
    if history is None:
        history = np.zeros((*qkv.shape[:2], width), dtype=qkv.dtype)
    next_history = np.concatenate((history, qkv), axis=-1)[..., -width:]
    return projected, state, next_history
```

### 9.1 从一次时间更新读起

1. `retain = np.exp(g)[..., None, None]` 将 `[B,H]` 转为 `[B,H,1,1]`。末尾两条轴共享同一个保留率。
2. `decayed * key_col` 用 key 的第 $i$ 个分量乘整个第 $i$ 行。沿倒数第二轴相加，得到 `[B,H,Dv]` 的回读值。
3. `error = v - predicted_value` 逐通道计算目标和预测之差。乘 `[B,H,1]` 的写入系数后，仍是一行 value 校正。
4. `key_col * correction[..., None, :]` 左侧为 `[B,H,Dk,1]`，右侧为 `[B,H,1,Dv]`，逐头形成 `[Dk,Dv]` 的外积。
5. `updated * query_col` 与读取旧值时采用同一个 key 轴求和。区别在于这一行已经将外积加入状态，读取方向换成了 query。

### 9.2 再看时间循环与整层边界

`gated_delta_rule` 先把所有时间的 Q/K 归一化，以便循环只关注状态。每轮从 `[:,t]` 取 `[B,H,D]` 的切片，把状态与输出各自接住。输出沿时间写入 `output[:,t]`。函数同时返回最后状态，因为 decode 需要在下一步继续用它。

`delta_mixer` 是组合入口，向前接投影和卷积，向后接 Gated RMSNorm。它返回分支输出、递归矩阵、卷积历史三项。整层重放读取本地权重，比较完整文本层输出，并把通过 NumPy prefill 得到的两份缓存交给下一步。

一个纯手算测试可以直接调用单步函数。下例已经归一化并缩放 query，避免在重复归一化时把 $\sqrt{2}$ 又除一遍。

```python
from importlib import import_module
import numpy as np

step = import_module("07_gated_delta_rule.impl").gated_delta_step
state = np.array([[1.0, 3.0], [-2.0, 4.0]])
o, state = step(
    state, np.array([0.5, 0.5]), np.array([1.0, 0.0]),
    np.array([3.0, 5.0]), np.array(np.log(0.5)), np.array(0.5),
)
np.testing.assert_allclose(state, [[1.75, 3.25], [-1.0, 2.0]])
np.testing.assert_allclose(o, [0.375, 2.625])
```

### 运行与对照

在算子集合根目录运行以下命令。共享校验入口读取本章旁边的 `.npy` 文件，比较每一张输出的形状、最大绝对误差和相对 L2。

```powershell
python -B -m 07_gated_delta_rule.impl
```

参考用例中的完整张量与误差见[逐张量验证报告](../validation.md)。

#### `decode`

| 本地文件 | 角色 | 形状 |
| --- | --- | --- |
| [beta.npy](reference/decode/beta.npy) | 输入、参数或索引 | `[1,1,16]` |
| [g.npy](reference/decode/g.npy) | 输入、参数或索引 | `[1,1,16]` |
| [initial_state.npy](reference/decode/initial_state.npy) | 输入、参数或索引 | `[1,16,128,128]` |
| [k.npy](reference/decode/k.npy) | 输入、参数或索引 | `[1,1,16,128]` |
| [norm_weight.npy](reference/decode/norm_weight.npy) | 输入、参数或索引 | `[128]` |
| [out_rows.npy](reference/decode/out_rows.npy) | 输入、参数或索引 | `[32,2048]` |
| [q.npy](reference/decode/q.npy) | 输入、参数或索引 | `[1,1,16,128]` |
| [ref_output.npy](reference/decode/ref_output.npy) | PyTorch 参考输出 | `[1,1,16,128]` |
| [ref_projected.npy](reference/decode/ref_projected.npy) | PyTorch 参考输出 | `[1,1,32]` |
| [ref_state.npy](reference/decode/ref_state.npy) | PyTorch 参考输出 | `[1,16,128,128]` |
| [v.npy](reference/decode/v.npy) | 输入、参数或索引 | `[1,1,16,128]` |
| [z.npy](reference/decode/z.npy) | 输入、参数或索引 | `[1,1,16,128]` |

#### `prefill`

| 本地文件 | 角色 | 形状 |
| --- | --- | --- |
| [beta.npy](reference/prefill/beta.npy) | 输入、参数或索引 | `[1,41,16]` |
| [g.npy](reference/prefill/g.npy) | 输入、参数或索引 | `[1,41,16]` |
| [k.npy](reference/prefill/k.npy) | 输入、参数或索引 | `[1,41,16,128]` |
| [norm_weight.npy](reference/prefill/norm_weight.npy) | 输入、参数或索引 | `[128]` |
| [out_rows.npy](reference/prefill/out_rows.npy) | 输入、参数或索引 | `[32,2048]` |
| [q.npy](reference/prefill/q.npy) | 输入、参数或索引 | `[1,41,16,128]` |
| [ref_output.npy](reference/prefill/ref_output.npy) | PyTorch 参考输出 | `[1,41,16,128]` |
| [ref_projected.npy](reference/prefill/ref_projected.npy) | PyTorch 参考输出 | `[1,41,32]` |
| [ref_state.npy](reference/prefill/ref_state.npy) | PyTorch 参考输出 | `[1,16,128,128]` |
| [v.npy](reference/prefill/v.npy) | 输入、参数或索引 | `[1,41,16,128]` |
| [z.npy](reference/prefill/z.npy) | 输入、参数或索引 | `[1,41,16,128]` |

真实两组样本各比较三个结果。Prefill 的核心读出最大误差约 $7.45\times10^{-8}$，最终状态约 $1.19\times10^{-6}$。首步 decode 核心读出最大误差约 $7.45\times10^{-9}$，最终状态约 $1.19\times10^{-7}$。验证时初始状态是 prefill 完成后留存的一份快照。[整层重放报告](../layer_validation.md)

---

### 9.3 再跑两个极小的独立验证

这个对象可以只用一个 batch 和一个头，状态甚至允许 key 通道数与 value 通道数不同。选择下面的数可以立刻暴露转置错误。

```python
from importlib import import_module
import numpy as np

step = import_module("07_gated_delta_rule.impl").gated_delta_step
state = np.array([[1., 2., 3.], [4., 5., 6.]])
k = np.array([0., 1.])
q = np.array([1., 0.])
v = np.array([3., 4., 5.])
readout, next_state = step(
    state, q, k, v, np.array(np.log(0.5)), np.array(0.25),
)
np.testing.assert_allclose(readout, [0.5, 1, 1.5])
np.testing.assert_allclose(next_state, [[0.5, 1., 1.5], [2.25, 2.875, 3.5]])
np.testing.assert_array_equal(state, [[1., 2., 3.], [4., 5., 6.]])
```

先整体衰减，新状态初值的第二行是 $(2,2.5,3)$。当前 key 只读第二行，目标 $(3,4,5)$，误差是 $(1,1.5,2)$。写四分之一，得到 $(2.25,2.875,3.5)$。query 只读第一行，正好看不到被定向写入的那一条，仍能看到全局衰减的效果。最后一个断言核对输入缓存没有被单步函数原地覆盖。

另一种测试让 query 为零，保留上一例的其它输入。此时 `readout` 严格为零，更新后的状态应与上一轮的 `next_state` 相同。这种检查从实现上确认代码中负责读出的 $q$ 没有被误用成负责写入的 $k$。

### 9.4 验证结果为什么同时看读出与下一状态

如果只比较当前 query 的读出，某个与 query 正交的状态误差可能暂时看不见。比如在上一小例子里，将状态的第二行意外改错，query $q=(1,0)$ 仍有相同输出。但后续使用 $q=(0,1)$ 就会出现问题。正因如此，参考用例同时对照 `ref_output.npy` 与完整的 `ref_state.npy`，并另外查看接过状态后的真实单 token decode。输出投影的切片比较检查这份正确的读出再经 z 门后能否接上后续分支。

---

### 9.5 从整个 mixer 的源入口向后切五个边界

读 `delta_mixer` 时难点通常不是某个单行乘法，而是 $S$ 的规则只占完整 mixer 的一段。可以沿真实层把每步暂时写成下表，先确定哪些轴发生变化。

| 顺序 | 值 | 典型 prefill 形状 | 为什么发生这次形状变化 |
| ---: | --- | --- | --- |
| 1 | 残差归一化后的 $x$ | `[1,41,1024]` | 上游提供 token 行 |
| 2 | qkv 投影 | `[1,41,6144]` | 三路投影拼在一条特征轴 |
| 3 | 因果卷积输入与输出 | `[1,6144,41]` | 卷积的时间轴放最后 |
| 4 | 拆好的 q、k、v | 各 `[1,41,16,128]` | 将每路 2048 维拆成头与头内通道 |
| 5 | 读取从状态得到的 $o$ | `[1,41,16,128]` | 状态的 key 轴被当前 q 归约 |
| 6 | 乘门拼头 | `[1,41,2048]` | 合并每头的 value 通道 |
| 7 | 输出投影 | `[1,41,1024]` | 与输入 residual 对齐 |

第 3 步之后，副路还有从 $x$ 算出的 $g,\beta$。它们的维度为 `[1,41,16]`。在第 4 步的每个头里，它们各是一对标量，不能与 Q、K 一起当成多出来的两个向量通道。另一份独立的 $z$ 到第 6 步才与 $o$ 相遇。

全层每次新的调用需要两份历史。第一份是步骤 2 保存过的 4 个原始卷积槽，进入步骤 3。第二份是步骤 5 在最后一个时刻留下的矩阵，进入下一次递推。表里的第 7 行还不是下一步要记的历史。它成为 residual 的增量，供更高层继续计算。当把完整推理画在白纸上时，可以先画出这两条跨时间的回边，再画通往下一层的向上箭头。

### 9.6 如何解释本次误差的数量级

Prefill 的参考是 PyTorch chunk 路径。一个 chunk 内可以用大块张量操作计算多个时刻的结果，本章 NumPy 每步用单独的外积和归约。两条路径表达的是同一递推，浮点上的乘加分组不保证逐位一致。所以验收同时看轴、所有张量元素和相对尺度，而不是要求在每处都给出绝对零。Decode 走的参考则更接近这里的显式单步操作。在单步以前仍需用真实快照初始化，防止两边继承的是不同状态。

本地文件的 `ref_projected.npy` 是 mixer 输出前 32 个通道的真实切片。它可以查出即使 core 输出对了，随后 z 门或合头错了的情况。对照真正完整的层时，`verify_layers.py` 用完整权重再跑两层、记录 cache。它与逐算子验证共享输入样本，但检查边界更早、出口更晚。[整层重放](../layer_validation.md)

---

### 9.7 用一个真实头手工对齐三份参考数组

若只研究一次 decode，不必加载模型权重，就可以取本章的样本。下面特意同时读取「从旧状态回读」和「更新后 query 读出」，以免两次读取在代码里只剩一个含混的变量。

```python
from pathlib import Path
import numpy as np

case = Path("07_gated_delta_rule/reference/decode")
read = lambda name: np.load(case / f"{name}.npy")
head = 13
k = read("k")[0, 0, head].astype(np.float64)
q = read("q")[0, 0, head].astype(np.float64)
v = read("v")[0, 0, head].astype(np.float64)
k /= np.sqrt(np.dot(k, k) + 1e-6)
q /= np.sqrt(np.dot(q, q) + 1e-6) * np.sqrt(q.size)
retain = np.exp(float(read("g")[0, 0, head]))
beta = float(read("beta")[0, 0, head])
old = read("initial_state")[0, head].astype(np.float64)
decayed = retain * old
predicted = decayed.T @ k
correction = beta * (v - predicted)
updated = decayed + np.outer(k, correction)
out = updated.T @ q

np.testing.assert_allclose(updated, read("ref_state")[0, head], atol=4e-5, rtol=4e-5)
np.testing.assert_allclose(out, read("ref_output")[0, 0, head], atol=4e-5, rtol=4e-5)
```

这里写 `decayed.T @ k` 是为了直接呈现公式，core 里按元素乘加则是为了同时保留 batch/head 轴。两种写法的数学含义一样。断言同时覆盖更新后的矩阵与当前 token 的读取结果。若要继续跟图中第 $(i,j)$ 格，可分别打印 `old[i,j]`、`decayed[i,j]`、`k[i]*correction[j]` 和 `updated[i,j]`。这四个值会告诉你此格从旧状态留下多少、本次又添了多少。

---

## 10. 沿着状态流查容易发生的错误

1. **把 $g$ 当成保留率直接乘。** $g$ 在对数域，真实乘数是 $\exp(g)$。例如 $g=-\log 2$ 时保留一半。
2. **读错时间点。** 求误差时用衰减后的 $\bar S_t$，当前 query 的最终读出用更新后的 $S_t$。读早一步会漏掉当期写入。
3. **把 $D_k$ 和 $D_v$ 轴认反。** 真实 checkpoint 两者都是 128，转置错误可能不报形状异常。用 `Dk=2, Dv=3` 的测试可以更容易定位。
4. **把 PyTorch 模型权重与序列状态混在一起。** 投影矩阵来自 checkpoint，$S$ 从空状态或缓存继承，每步跟着请求改变。
5. **decode 从零开始或只传一份缓存。** 卷积历史决定当前 Q/K/V 的局部上下文，递归矩阵决定更早的记忆。需要分别交给同一层。

沿下面四行，可以重新对照手算与代码。

| 问题 | 操作 | 产物 |
| --- | --- | --- |
| 旧历史先留多少 | $\exp(g_t)S_{t-1}$ | 衰减后的状态 |
| 当前 key 已经会预测什么 | $\bar S_t^\top k_t$ | 旧回读 |
| 往目标该改多少 | $k_t[\beta_t(v_t-p_t)]^\top$ | 一张秩一增量 |
| 该给当前 token 什么 | $S_t^\top\tilde q_t$ | 送过去做门控读出的向量 |
