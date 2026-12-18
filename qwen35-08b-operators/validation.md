# NumPy 与 PyTorch 激活值对照

40 组样本，79/79 个输出张量通过。
逐元素判据为 |numpy - torch| ≤ 4e-05 + 4e-05 × |torch|，整数数组要求完全相等。
相对 L2 为 ‖numpy − torch‖₂ / ‖torch‖₂。

| 算子 / 用例 | 输出 | 形状 | 最大绝对误差 | RMSE | 相对 L2 | 结果 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| [01_token_embedding](01_token_embedding/README.md) / prompt | output | 1×41×1024 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 通过 |
| [02_linear](02_linear/README.md) / delta_a | output | 1×41×16 | 2.861e-06 | 6.489e-07 | 2.062e-07 | 通过 |
| [02_linear](02_linear/README.md) / vision_output | output | 64×768 | 1.192e-06 | 7.836e-08 | 2.172e-07 | 通过 |
| [03_normalization](03_normalization/README.md) / decoder_input | output | 1×41×1024 | 3.815e-06 | 9.485e-08 | 6.974e-08 | 通过 |
| [03_normalization](03_normalization/README.md) / final | output | 1×41×1024 | 3.815e-06 | 2.679e-07 | 6.458e-08 | 通过 |
| [03_normalization](03_normalization/README.md) / key_head | output | 1×41×2×256 | 1.907e-06 | 9.675e-08 | 6.820e-08 | 通过 |
| [03_normalization](03_normalization/README.md) / query_head | output | 1×41×8×256 | 1.431e-06 | 8.545e-08 | 6.362e-08 | 通过 |
| [03_normalization](03_normalization/README.md) / vision | output | 64×768 | 9.537e-07 | 5.171e-08 | 8.958e-08 | 通过 |
| [04_activations](04_activations/README.md) / text_activations | sigmoid | 1×41×16 | 1.192e-07 | 3.611e-08 | 6.576e-08 | 通过 |
| [04_activations](04_activations/README.md) / text_activations | silu | 1×41×3584 | 7.153e-07 | 1.131e-08 | 7.297e-08 | 通过 |
| [04_activations](04_activations/README.md) / text_activations | softplus | 1×41×16 | 4.768e-07 | 6.546e-08 | 2.001e-08 | 通过 |
| [04_activations](04_activations/README.md) / vision_activations | gelu | 16×3072 | 2.384e-07 | 3.733e-08 | 1.839e-07 | 通过 |
| [04_activations](04_activations/README.md) / vision_activations | gelu_tanh | 64×3072 | 4.167e-07 | 1.919e-08 | 5.355e-08 | 通过 |
| [05_causal_conv1d](05_causal_conv1d/README.md) / decode | output | 1×6144×1 | 1.192e-07 | 8.828e-09 | 6.419e-08 | 通过 |
| [05_causal_conv1d](05_causal_conv1d/README.md) / prefill | output | 1×6144×41 | 1.907e-06 | 1.212e-08 | 8.461e-08 | 通过 |
| [06_delta_gates](06_delta_gates/README.md) / decode | beta | 1×1×16 | 5.960e-08 | 2.006e-08 | 4.636e-08 | 通过 |
| [06_delta_gates](06_delta_gates/README.md) / decode | g | 1×1×16 | 2.384e-07 | 5.960e-08 | 4.102e-08 | 通过 |
| [06_delta_gates](06_delta_gates/README.md) / prefill | beta | 1×41×16 | 1.192e-07 | 3.611e-08 | 6.576e-08 | 通过 |
| [06_delta_gates](06_delta_gates/README.md) / prefill | g | 1×41×16 | 1.907e-06 | 1.597e-07 | 8.787e-08 | 通过 |
| [07_gated_delta_rule](07_gated_delta_rule/README.md) / decode | output | 1×1×16×128 | 7.451e-09 | 2.970e-10 | 5.303e-08 | 通过 |
| [07_gated_delta_rule](07_gated_delta_rule/README.md) / decode | projected | 1×1×32 | 5.960e-08 | 1.289e-08 | 7.968e-08 | 通过 |
| [07_gated_delta_rule](07_gated_delta_rule/README.md) / decode | state | 1×16×128×128 | 1.192e-07 | 8.047e-10 | 2.698e-08 | 通过 |
| [07_gated_delta_rule](07_gated_delta_rule/README.md) / prefill | output | 1×41×16×128 | 7.451e-08 | 6.513e-10 | 1.785e-07 | 通过 |
| [07_gated_delta_rule](07_gated_delta_rule/README.md) / prefill | projected | 1×41×32 | 2.384e-07 | 2.569e-08 | 1.999e-07 | 通过 |
| [07_gated_delta_rule](07_gated_delta_rule/README.md) / prefill | state | 1×16×128×128 | 1.192e-06 | 8.625e-09 | 2.912e-07 | 通过 |
| [08_gated_rmsnorm](08_gated_rmsnorm/README.md) / decode | output | 16×128 | 7.153e-07 | 1.781e-08 | 1.466e-07 | 通过 |
| [08_gated_rmsnorm](08_gated_rmsnorm/README.md) / prefill | output | 656×128 | 5.960e-07 | 1.064e-08 | 1.033e-07 | 通过 |
| [09_rotary_embedding](09_rotary_embedding/README.md) / decode | cos | 1×1×64 | 1.305e-07 | 3.597e-08 | 3.926e-08 | 通过 |
| [09_rotary_embedding](09_rotary_embedding/README.md) / decode | k | 1×2×1×256 | 5.758e-07 | 4.738e-08 | 3.296e-08 | 通过 |
| [09_rotary_embedding](09_rotary_embedding/README.md) / decode | q | 1×8×1×256 | 5.394e-07 | 4.268e-08 | 3.249e-08 | 通过 |
| [09_rotary_embedding](09_rotary_embedding/README.md) / decode | sin | 1×1×64 | 2.936e-07 | 6.017e-08 | 1.502e-07 | 通过 |
| [09_rotary_embedding](09_rotary_embedding/README.md) / prefill | cos | 1×41×64 | 7.842e-07 | 5.669e-08 | 6.005e-08 | 通过 |
| [09_rotary_embedding](09_rotary_embedding/README.md) / prefill | k | 1×2×41×256 | 1.893e-06 | 3.921e-08 | 2.764e-08 | 通过 |
| [09_rotary_embedding](09_rotary_embedding/README.md) / prefill | q | 1×8×41×256 | 1.847e-06 | 4.957e-08 | 3.690e-08 | 通过 |
| [09_rotary_embedding](09_rotary_embedding/README.md) / prefill | sin | 1×41×64 | 6.258e-07 | 5.303e-08 | 1.608e-07 | 通过 |
| [09_rotary_embedding](09_rotary_embedding/README.md) / vision | cos | 64×64 | 1.380e-07 | 2.330e-08 | 2.496e-08 | 通过 |
| [09_rotary_embedding](09_rotary_embedding/README.md) / vision | k | 64×12×64 | 8.097e-07 | 6.491e-08 | 4.176e-08 | 通过 |
| [09_rotary_embedding](09_rotary_embedding/README.md) / vision | q | 64×12×64 | 6.661e-07 | 7.121e-08 | 4.096e-08 | 通过 |
| [09_rotary_embedding](09_rotary_embedding/README.md) / vision | sin | 64×64 | 1.072e-07 | 1.592e-08 | 4.440e-08 | 通过 |
| [10_softmax](10_softmax/README.md) / decode | output | 1×8×1×42 | 2.980e-08 | 3.558e-09 | 6.518e-08 | 通过 |
| [10_softmax](10_softmax/README.md) / prefill | output | 1×8×41×41 | 2.384e-07 | 6.096e-09 | 6.505e-08 | 通过 |
| [10_softmax](10_softmax/README.md) / vision | output | 1×12×64×64 | 2.384e-07 | 3.806e-09 | 7.490e-08 | 通过 |
| [11_gated_gqa](11_gated_gqa/README.md) / decode | output | 1×1×2048 | 1.362e-07 | 1.089e-08 | 1.650e-07 | 通过 |
| [11_gated_gqa](11_gated_gqa/README.md) / decode | projected | 1×1×32 | 3.404e-08 | 8.969e-09 | 1.533e-07 | 通过 |
| [11_gated_gqa](11_gated_gqa/README.md) / decode | q_raw | 1×1×8×256 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 通过 |
| [11_gated_gqa](11_gated_gqa/README.md) / decode | weights | 1×8×1×42 | 2.532e-07 | 2.899e-08 | 5.311e-07 | 通过 |
| [11_gated_gqa](11_gated_gqa/README.md) / prefill | output | 1×41×2048 | 1.147e-06 | 3.255e-08 | 4.452e-07 | 通过 |
| [11_gated_gqa](11_gated_gqa/README.md) / prefill | projected | 1×41×32 | 2.161e-07 | 2.188e-08 | 4.264e-07 | 通过 |
| [11_gated_gqa](11_gated_gqa/README.md) / prefill | q_raw | 1×41×8×256 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 通过 |
| [11_gated_gqa](11_gated_gqa/README.md) / prefill | weights | 1×8×41×41 | 1.836e-06 | 8.283e-08 | 8.839e-07 | 通过 |
| [12_swiglu](12_swiglu/README.md) / layer0 | hidden | 1×41×3584 | 4.768e-07 | 3.488e-09 | 8.605e-08 | 通过 |
| [12_swiglu](12_swiglu/README.md) / layer0 | output | 1×41×32 | 1.490e-07 | 1.339e-08 | 2.846e-07 | 通过 |
| [13_residual](13_residual/README.md) / full_decode | after_mixer | 1×1×1024 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 通过 |
| [13_residual](13_residual/README.md) / full_decode | output | 1×1×1024 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 通过 |
| [13_residual](13_residual/README.md) / full_layer | after_mixer | 1×41×1024 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 通过 |
| [13_residual](13_residual/README.md) / full_layer | output | 1×41×1024 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 通过 |
| [13_residual](13_residual/README.md) / linear_decode | after_mixer | 1×1×1024 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 通过 |
| [13_residual](13_residual/README.md) / linear_decode | output | 1×1×1024 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 通过 |
| [13_residual](13_residual/README.md) / linear_layer | after_mixer | 1×41×1024 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 通过 |
| [13_residual](13_residual/README.md) / linear_layer | output | 1×41×1024 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 通过 |
| [13_residual](13_residual/README.md) / vision_block | after_mixer | 64×768 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 通过 |
| [13_residual](13_residual/README.md) / vision_block | output | 64×768 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 通过 |
| [14_lm_head](14_lm_head/README.md) / decode | logits | 1×1×42 | 5.722e-06 | 9.650e-07 | 9.072e-08 | 通过 |
| [14_lm_head](14_lm_head/README.md) / prefill | logits | 1×1×44 | 9.537e-07 | 2.797e-07 | 3.509e-08 | 通过 |
| [15_vision_patch_embed](15_vision_patch_embed/README.md) / image | output | 64×768 | 5.007e-06 | 2.580e-07 | 5.206e-07 | 通过 |
| [16_vision_position](16_vision_position/README.md) / image | coordinates | 64×2 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 通过 |
| [16_vision_position](16_vision_position/README.md) / image | output | 64×768 | 1.064e-06 | 2.693e-08 | 6.017e-08 | 通过 |
| [16_vision_position](16_vision_position/README.md) / image | position | 64×768 | 1.064e-06 | 2.436e-08 | 1.648e-07 | 通过 |
| [17_vision_attention](17_vision_attention/README.md) / block0 | context | 64×768 | 1.414e-06 | 4.711e-08 | 1.720e-07 | 通过 |
| [17_vision_attention](17_vision_attention/README.md) / block0 | output | 64×768 | 1.147e-06 | 7.641e-08 | 2.118e-07 | 通过 |
| [17_vision_attention](17_vision_attention/README.md) / block0 | weights | 1×12×64×64 | 1.273e-06 | 2.944e-08 | 5.793e-07 | 通过 |
| [18_vision_mlp](18_vision_mlp/README.md) / block0 | hidden | 64×3072 | 4.167e-07 | 1.919e-08 | 5.355e-08 | 通过 |
| [18_vision_mlp](18_vision_mlp/README.md) / block0 | output | 64×32 | 5.057e-07 | 8.333e-08 | 2.239e-07 | 通过 |
| [19_patch_merger](19_patch_merger/README.md) / image | grouped | 16×3072 | 1.431e-06 | 5.948e-08 | 9.579e-08 | 通过 |
| [19_patch_merger](19_patch_merger/README.md) / image | hidden | 16×3072 | 2.384e-07 | 3.733e-08 | 1.839e-07 | 通过 |
| [19_patch_merger](19_patch_merger/README.md) / image | output | 16×32 | 9.537e-07 | 9.220e-08 | 1.513e-07 | 通过 |
| [20_vision_token_injection](20_vision_token_injection/README.md) / image_text | delta | 1×1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 通过 |
| [20_vision_token_injection](20_vision_token_injection/README.md) / image_text | embeddings | 1×41×1024 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 通过 |
| [20_vision_token_injection](20_vision_token_injection/README.md) / image_text | positions | 3×1×41 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 通过 |
