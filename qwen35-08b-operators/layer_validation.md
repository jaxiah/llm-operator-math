# 整层重放对照（使用本地 checkpoint 的全部相关权重）

6 组样本，14/14 个输出张量通过。
逐元素判据为 |numpy - torch| ≤ 4e-05 + 4e-05 × |torch|，整数数组要求完全相等。
相对 L2 为 ‖numpy − torch‖₂ / ‖torch‖₂。

| 算子 / 用例 | 输出 | 形状 | 最大绝对误差 | RMSE | 相对 L2 | 结果 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| [13_residual](13_residual/README.md) / linear_layer | state | 1×16×128×128 | 1.848e-06 | 1.227e-08 | 4.143e-07 | 通过 |
| [13_residual](13_residual/README.md) / linear_layer | conv_cache | 1×6144×4 | 8.583e-06 | 3.613e-07 | 2.302e-07 | 通过 |
| [13_residual](13_residual/README.md) / linear_layer | mixer | 1×41×1024 | 3.576e-07 | 2.060e-08 | 5.276e-07 | 通过 |
| [13_residual](13_residual/README.md) / linear_layer | block | 1×41×1024 | 4.768e-07 | 2.618e-08 | 2.138e-07 | 通过 |
| [13_residual](13_residual/README.md) / linear_decode | state | 1×16×128×128 | 1.788e-06 | 1.210e-08 | 4.058e-07 | 通过 |
| [13_residual](13_residual/README.md) / linear_decode | mixer | 1×1×1024 | 5.029e-08 | 1.137e-08 | 2.562e-07 | 通过 |
| [13_residual](13_residual/README.md) / linear_decode | block | 1×1×1024 | 5.588e-08 | 1.519e-08 | 3.346e-07 | 通过 |
| [13_residual](13_residual/README.md) / full_layer | mixer | 1×41×1024 | 3.014e-07 | 3.305e-08 | 1.192e-06 | 通过 |
| [13_residual](13_residual/README.md) / full_layer | block | 1×41×1024 | 5.041e-07 | 3.730e-08 | 3.348e-07 | 通过 |
| [13_residual](13_residual/README.md) / full_decode | mixer | 1×1×1024 | 4.881e-08 | 1.368e-08 | 5.943e-07 | 通过 |
| [13_residual](13_residual/README.md) / full_decode | block | 1×1×1024 | 1.008e-07 | 2.032e-08 | 3.435e-07 | 通过 |
| [13_residual](13_residual/README.md) / vision_block | mixer | 64×768 | 2.966e-06 | 1.038e-07 | 2.877e-07 | 通过 |
| [13_residual](13_residual/README.md) / vision_block | block | 64×768 | 1.920e-06 | 1.499e-07 | 4.129e-07 | 通过 |
| [19_patch_merger](19_patch_merger/README.md) / image | merged | 16×1024 | 1.431e-06 | 6.096e-08 | 3.209e-07 | 通过 |
