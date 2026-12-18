# Qwen3.5-0.8B 算子数学笔记

以一次实际的图像问答串起视觉编码器、图文融合、混合文本 decoder 和输出词表。每篇包含数学推导、可运行的 NumPy 实现、示意图，以及放在实现旁边的真实参考输入和输出。

第一次阅读时，从[完整推理导读](inference-walkthrough.md)开始。它以蓝色方块问答为线索，分别拆开视觉 block 和文本 block，用 PyTorch 风格代码串起两套网络的叠层、图文融合、prefill 和缓存 decode。DeltaNet 一节还有三步手算。

从下表挑一篇时，可以先跟着「动机 → 推导 → 手算 → 概念图」走一遍，再看本次问答的真实张量和 NumPy 实现。每章的 `concept.png` 来自该章的小算例或合成曲线，`figure.png` 保留先前的资料图和实跑图。公式里的轴、代码里的形状和 `reference/` 的文件按同一计算顺序组织。

## 这次模型看到了什么

![这次推理的输入，一张白底蓝色方块图](sample.png)

问题是 “What color is the square? Answer in one word.” 模型的首个生成 token 是 ` blue`（ID 6105），解码后的答案是 `blue`。使用本地原始 safetensors 权重，PyTorch `2.14.1+cu130`、Transformers `5.27.1` 在 CPU 上以 FP32 做 eager 推理。模板、实际 token ID、网格大小、生成 ID 和环境信息都在 [run.json](run.json)。

1. **视觉编码。** $128\times128$ RGB 图像经处理器变成 64 个空间 patch。Conv3d 把每个 `3×2×16×16` 输入块映射到 768 维。加上插值的绝对位置向量后，经过 12 个视觉 block。Patch Merger 再把 $2\times2$ 的局部组拼接并投影，得到 `[16,1024]`。
2. **图文融合。** 词嵌入得到 `[1,41,1024]`。索引 4–19 的 16 个占位向量被真实图像向量替换。图像位置以 `[1,4,4]` 网格分配 T/H/W 坐标。
3. **文本 prefill。** 24 层按「3 层 Gated DeltaNet + 1 层门控 GQA」重复 6 次。两类层都有两处 RMSNorm、SwiGLU 和 residual。笔记用第 0 层讲 DeltaNet，用第 3 层讲 GQA。
4. **输出和 decode。** 最后一个 prompt 位置经过最终 RMSNorm 和共享权重的 LM Head，得到 248,320 个词表分数。从完整 logits 取最大值并将生成 token 送回。DeltaNet 继承卷积历史和矩阵状态，GQA 则追加 K/V。样本包含这次首步带缓存 decode 的算子值。

## 笔记索引

### 视觉链路

| 章节 | 这次推理的张量与问题 |
| --- | --- |
| [15 · Conv3d Patch Embedding](15_vision_patch_embed/README.md) | 一个 RGB patch 怎样投到 768 维 |
| [16 · 视觉绝对位置](16_vision_position/README.md) | 学习表的 48×48 网格怎样取到实际 8×8 网格上 |
| [03 · 归一化](03_normalization/README.md) | 视觉 LayerNorm 与文本 RMSNorm 分别沿什么轴计算 |
| [09 · RoPE](09_rotary_embedding/README.md) | 视觉二维 RoPE 和 decoder 的部分 M-RoPE 怎样分配轴和频率 |
| [17 · 视觉注意力](17_vision_attention/README.md) | 每个 patch 如何从同一图中的其他 patch 读取信息 |
| [18 · 视觉 MLP](18_vision_mlp/README.md) | 视觉特征怎样经 tanh-GELU 改变 |
| [19 · Patch Merger](19_patch_merger/README.md) | 64 个 patch 如何生成 16 个文本宽度的视觉向量 |
| [20 · 图文注入与位置](20_vision_token_injection/README.md) | 16 个视觉向量怎样替换占位，并进入 M-RoPE |

### 文本链路

| 章节 | 这次推理的张量与问题 |
| --- | --- |
| [01 · Token Embedding](01_token_embedding/README.md) | 41 个 token ID 怎样查到 1024 维向量 |
| [02 · Linear](02_linear/README.md) | 固定一个输出通道时，每个输入分量怎样贡献 |
| [04 · 激活函数](04_activations/README.md) | Sigmoid、Softplus、SiLU 以及两种 GELU |
| [05 · 因果深度卷积](05_causal_conv1d/README.md) | DeltaNet 的 Q/K/V 怎样读取局部时间窗口 |
| [06 · DeltaNet 的两个门](06_delta_gates/README.md) | 当前值写入比例和旧状态保留率怎样产生 |
| [07 · Gated Delta Rule](07_gated_delta_rule/README.md) | 从平方误差推导矩阵状态的衰减、秩一更新和读出 |
| [08 · Gated RMSNorm](08_gated_rmsnorm/README.md) | 递推输出怎样先归一化再乘 SiLU 门 |
| [10 · Softmax](10_softmax/README.md) | mask 后的注意力分数怎样变成概率 |
| [11 · 门控 GQA](11_gated_gqa/README.md) | 8 个 Q 头怎样共享 2 个 KV 头，输出门加在哪里 |
| [12 · SwiGLU](12_swiglu/README.md) | 两条 3584 维投影怎样做逐通道乘法 |
| [13 · 残差连接](13_residual/README.md) | 每个 block 在哪两处加入分支输出 |
| [14 · LM Head](14_lm_head/README.md) | 共享词表权重怎样产生首个答案 token 的 logits |

## 怎么运行

在本目录执行以下 PowerShell 命令。`verify.py` 只需要 NumPy 和随目录保存的 `.npy` 文件。

```powershell
$py = 'D:\swe-loop-exp\common\.venv\Scripts\python.exe'
$model = 'D:\swe-loop-exp\common\models\qwen3.5-0.8b'
& $py -B verify.py 07                 # 重放第七章
& $py -B verify.py --report           # 重放所有章节并更新 validation.md
& $py -B verify_layers.py --model $model --report  # 读完整权重，重放代表层
& $py -B dump_activations.py --model $model        # 用同一个图文问题重新采集
```

图都已生成。需要重画时，在有 NumPy、Matplotlib、Pillow 的 Python 环境运行 `python -B plot_figures.py`。

章内的 NumPy 实现也能单独运行，例如 `python -B -m 07_gated_delta_rule.impl`。重画合成概念图只需 NumPy 和 Matplotlib，运行 `python -B plot_concepts.py 07` 作第 07 章，省略章号则生成全部。概念图脚本直接使用手算数字，生成时无需模型权重或激活文件。

## 参考数组与验证范围

- 每个章节目录有 `README.md`、`impl.py`、`figure.png` 和 `reference/<用例>/`。普通文件名是计算所需的输入或参数，`ref_*.npy` 是参考输出。阵列保留采集时的形状。浮点参考值用 FP32 保存。
- 章节级重放有 **40 组用例、79 个输出张量**。逐元素误差判据为 `|NumPy − PyTorch| ≤ 4e-5 + 4e-5 × |PyTorch|`，整数位置要求精确相等。本次 **79/79 通过**，最大绝对误差约 **5.72e-6**，来自首步 decode 的 LM Head。每个输出的形状、最大绝对误差、RMSE、相对 L2 见[验证报告](validation.md)。
- 为缩小样本，有些宽 Linear 保存真实入口与若干输出行。LM Head 保存固定词表行和全词表 top 12 的并集。`verify_layers.py` 读本地完整权重，从真实层输入重放第 0、3 文本层、视觉 block 0 和 Patch Merger。两个文本层用 NumPy 算出的 prefill 缓存衔接首步 decode。本次整层检查 **14/14 通过**，最大绝对误差约 **8.58e-6**，来自 DeltaNet 卷积缓存。见[整层重放报告](layer_validation.md)。
- PyTorch oracle 来自这次真实问答的模块钩子和内部函数入口。Softmax 的输入分数、个别逐元素激活和视觉绝对位置加权和由采到的实参在 PyTorch 中复现。NumPy 的误差以算子或代表层为单位测量。完整图文回答由 Transformers 生成。本集合聚焦单张图的正常推理路径。

## 依据

架构、张量形状和门控顺序以本机 checkpoint 的 `config.json` 与本机安装的 `transformers/models/qwen3_5/modeling_qwen3_5.py` 为准，版本和源码摘要见 [run.json](run.json)。Qwen 的模型卡和 Transformers 的模型文档提供模型接口与公开说明。[Qwen3.5-0.8B 模型卡](https://huggingface.co/Qwen/Qwen3.5-0.8B) · [Transformers Qwen3.5 文档](https://huggingface.co/docs/transformers/model_doc/qwen3_5)
