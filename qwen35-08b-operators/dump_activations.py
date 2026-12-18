"""用本地 Qwen3.5-0.8B 跑一次图像问答并采集算子边界。"""

import argparse
from contextlib import ExitStack
from functools import wraps
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor, __version__ as transformers_version
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = Path(r"D:\swe-loop-exp\common\models\qwen3.5-0.8b")
QUESTION = "What color is the square? Answer in one word."
ROWS = slice(0, 32)


class Capture:
    def __init__(self):
        self.modules = {}
        self.raw = {}
        self.active = False

    def listen(self, stack, name, module):
        def record(_, args, kwargs, output):
            self.modules[name] = (args, kwargs, output)

        handle = module.register_forward_hook(record, with_kwargs=True)
        stack.callback(handle.remove)

    def listen_scope(self, stack, module):
        def enter(*_):
            self.active = True

        def leave(*_):
            self.active = False

        stack.callback(module.register_forward_pre_hook(enter).remove)
        stack.callback(module.register_forward_hook(leave).remove)

    def wrap(self, stack, name, observer):
        original = getattr(hf, name)

        @wraps(original)
        def wrapped(*args, **kwargs):
            return observer(original, *args, **kwargs)

        stack.enter_context(patch.object(hf, name, wrapped))

    def x(self, name):
        args, kwargs, _ = self.modules[name]
        return args[0] if args else kwargs["hidden_states"]

    def y(self, name):
        return self.modules[name][2]


def listen(c, stack, model):
    lm, visual = model.model.language_model, model.model.visual
    l0, l3 = lm.layers[0], lm.layers[3]
    delta, full, block = l0.linear_attn, l3.self_attn, visual.blocks[0]
    for module in (delta, full):
        c.listen_scope(stack, module)
    modules = {
        "embedding": lm.embed_tokens, "text_rope": lm.rotary_emb, "final_norm": lm.norm,
        "l0": l0, "l0_pre": l0.input_layernorm, "l0_post": l0.post_attention_layernorm,
        "delta": delta, "a": delta.in_proj_a, "b": delta.in_proj_b,
        "delta_norm": delta.norm, "l0_mlp": l0.mlp, "gate": l0.mlp.gate_proj,
        "up": l0.mlp.up_proj, "down": l0.mlp.down_proj,
        "l3": l3, "l3_post": l3.post_attention_layernorm, "full": full, "l3_mlp": l3.mlp,
        "query_proj": full.q_proj, "q_norm": full.q_norm, "k_norm": full.k_norm,
        "o_proj": full.o_proj, "head": model.lm_head,
        "patch": visual.patch_embed, "pos_rows": visual.pos_embed, "vision_rope": visual.rotary_emb,
        "vb": block, "vis_norm": block.norm1, "vis_post": block.norm2, "vis_attn": block.attn,
        "vis_qkv": block.attn.qkv, "vis_proj": block.attn.proj, "vis_mlp": block.mlp,
        "vis_fc1": block.mlp.linear_fc1, "vis_fc2": block.mlp.linear_fc2,
        "merger": visual.merger, "merge_fc1": visual.merger.linear_fc1,
        "merge_fc2": visual.merger.linear_fc2,
    }
    for name, module in modules.items():
        c.listen(stack, name, module)

    def conv(original, conv1d, x, cache, layer, **kwargs):
        history = cache.get_conv_state(layer, state_idx=0) if c.active and cache is not None else None
        if history is not None:
            history = history.clone()
        y = original(conv1d, x, cache, layer, **kwargs)
        if c.active:
            c.raw["conv"] = (x, conv1d.weight.squeeze(1), history, y)
        return y

    def delta_rule(original, q, k, v, **kwargs):
        initial_state = kwargs["initial_state"]
        if c.active and initial_state is not None:
            initial_state = initial_state.clone()
        result = original(q, k, v, **kwargs)
        if c.active:
            c.raw["rule"] = (q, k, v, kwargs["g"], kwargs["beta"], initial_state, *result)
        return result

    def attention(original, module, q, k, v, attention_mask, scaling, **kwargs):
        mask = attention_mask
        result = original(module, q, k, v, mask, scaling, **kwargs)
        if module is full or module is block.attn:
            scores = (q @ k.repeat_interleave(module.num_key_value_groups, dim=1).transpose(-1, -2)) * scaling
            if mask is not None:
                scores = scores + mask
            key = "full_attention" if module is full else "vision_attention"
            c.raw[key] = (q, k, v, mask, *result, scores)
        return result

    def text_rope(original, q, k, cos, sin, **kwargs):
        result = original(q, k, cos, sin, **kwargs)
        if c.active:
            c.raw["text_rotation"] = (q, k, *result)
        return result

    def vision_rope(original, q, k, cos, sin):
        result = original(q, k, cos, sin)
        c.raw.setdefault("vision_rotation", (q, k, *result))
        return result

    def interpolation(original, *args, **kwargs):
        indices, weights = original(*args, **kwargs)
        c.raw["interpolation_weights"] = weights
        return indices, weights

    c.wrap(stack, "causal_conv1d_forward", conv)
    c.wrap(stack, "torch_chunk_gated_delta_rule", delta_rule)
    c.wrap(stack, "torch_recurrent_gated_delta_rule", delta_rule)
    c.wrap(stack, "eager_attention_forward", attention)
    c.wrap(stack, "apply_rotary_pos_emb", text_rope)
    c.wrap(stack, "apply_rotary_pos_emb_vision", vision_rope)
    c.wrap(stack, "get_vision_interpolation_indices_and_weights", interpolation)


def save(operator, case, **arrays):
    folder, = ROOT.glob(f"{operator:02d}_*")
    target = folder / "reference" / case
    target.mkdir(parents=True, exist_ok=True)
    for name, tensor in arrays.items():
        if tensor is not None:
            array = tensor.detach().cpu().numpy() if torch.is_tensor(tensor) else np.asarray(tensor)
            np.save(target / f"{name}.npy", array, allow_pickle=False)
    print(f"  {folder.name}/{case}", flush=True)


def dump_text(c, model, phase):
    lm = model.model.language_model
    delta, full = lm.layers[0].linear_attn, lm.layers[3].self_attn
    q, k, v, g, beta, initial_state, core, state = c.raw["rule"]
    x, conv_weight, history, convolved = c.raw["conv"]
    save(5, phase, x=x, weight=conv_weight, history=history, ref_output=convolved)
    save(6, phase, a=c.y("a"), b=c.y("b"), a_log=delta.A_log, dt_bias=delta.dt_bias,
         ref_g=g, ref_beta=beta)
    (core_flat, z), _, gated = c.modules["delta_norm"]
    save(7, phase, q=q, k=k, v=v, g=g, beta=beta, initial_state=initial_state,
         z=z.reshape_as(core), norm_weight=delta.norm.weight, out_rows=delta.out_proj.weight[ROWS],
         ref_output=core, ref_state=state, ref_projected=c.y("delta")[..., ROWS])
    save(8, phase, x=core_flat, z=z, weight=delta.norm.weight, ref_output=gated)
    (_, positions), _, (cos, sin) = c.modules["text_rope"]
    q0, k0, q1, k1 = c.raw["text_rotation"]
    save(9, phase, q=q0, k=k0, positions=positions, theta=lm.config.rope_parameters["rope_theta"],
         ref_cos=cos, ref_sin=sin, ref_q=q1, ref_k=k1)
    q, k, v, mask, _, probs, scores = c.raw["full_attention"]
    save(10, phase, scores=scores, ref_output=probs)
    save(11, phase, q=q, k=k, v=v, mask=mask, q_projected=c.y("query_proj"),
         out_rows=full.o_proj.weight[ROWS], ref_q_raw=c.x("q_norm"),
         ref_weights=probs, ref_output=c.x("o_proj"),
         ref_projected=c.y("full")[0][..., ROWS])
    if phase == "decode":
        save(13, "linear_decode", x=c.x("l0"), mixer=c.y("delta"), mlp=c.y("l0_mlp"),
             ref_after_mixer=c.x("l0_post"), ref_output=c.y("l0"))
        save(13, "full_decode", x=c.x("l3"), mixer=c.y("full")[0], mlp=c.y("l3_mlp"),
             ref_after_mixer=c.x("l3_post"), ref_output=c.y("l3"))
    logits = c.y("head")
    top = logits[0, -1].topk(12).indices
    ids = torch.cat((torch.arange(32), top)).unique(sorted=True)
    save(14, phase, hidden=c.x("head"), rows=model.lm_head.weight[ids], ids=ids,
         top_ids=top, ref_logits=logits[..., ids])
    if phase != "prefill":
        return

    ids = c.x("embedding")
    subset = ids.unique(sorted=True)
    save(1, "prompt", ids=ids, row_ids=subset, rows=lm.embed_tokens.weight[subset],
         ref_output=c.y("embedding"))
    save(2, "delta_a", x=c.x("a"), weight=delta.in_proj_a.weight, ref_output=c.y("a"))
    for case, label, module in (
        ("decoder_input", "l0_pre", lm.layers[0].input_layernorm),
        ("query_head", "q_norm", full.q_norm),
        ("key_head", "k_norm", full.k_norm),
        ("final", "final_norm", lm.norm),
    ):
        save(3, case, x=c.x(label), weight=module.weight, ref_output=c.y(label))
    mlp = lm.layers[0].mlp
    shifted_a = c.y("a") + delta.dt_bias
    save(4, "text_activations", silu=c.y("gate"), sigmoid=c.y("b"), softplus=shifted_a,
         ref_silu=mlp.act_fn(c.y("gate")), ref_sigmoid=beta,
         ref_softplus=torch.nn.functional.softplus(shifted_a))
    save(12, "layer0", gate=c.y("gate"), up=c.y("up"), down_rows=mlp.down_proj.weight[ROWS],
         ref_hidden=c.x("down"), ref_output=c.y("l0_mlp")[..., ROWS])
    save(13, "linear_layer", x=c.x("l0"), mixer=c.y("delta"), mlp=c.y("l0_mlp"),
         ref_after_mixer=c.x("l0_post"), ref_output=c.y("l0"))
    save(13, "full_layer", x=c.x("l3"), mixer=c.y("full")[0], mlp=c.y("l3_mlp"),
         ref_after_mixer=c.x("l3_post"), ref_output=c.y("l3"))


def dump_vision(c, model, inputs, output):
    visual = model.model.visual
    block, merger = visual.blocks[0], visual.merger
    save(2, "vision_output", x=c.x("vis_proj"), weight=block.attn.proj.weight,
         bias=block.attn.proj.bias, ref_output=c.y("vis_proj"))
    save(3, "vision", x=c.x("vis_norm"), weight=block.norm1.weight,
         bias=block.norm1.bias, ref_output=c.y("vis_norm"))
    save(4, "vision_activations", gelu_tanh=c.y("vis_fc1"), gelu=c.y("merge_fc1"),
         ref_gelu_tanh=c.x("vis_fc2"), ref_gelu=c.x("merge_fc2"))
    (_, positions), _, (cos, sin) = c.modules["vision_rope"]
    q0, k0, q1, k1 = c.raw["vision_rotation"]
    save(9, "vision", q=q0, k=k0, positions=positions, theta=visual.config.rope_parameters["rope_theta"],
         ref_cos=cos, ref_sin=sin, ref_q=q1, ref_k=k1)
    _, _, _, _, _, probs, scores = c.raw["vision_attention"]
    save(10, "vision", scores=scores, ref_output=probs)
    save(13, "vision_block", x=c.x("vb"), mixer=c.y("vis_attn"), mlp=c.y("vis_mlp"),
         ref_after_mixer=c.x("vis_post"), ref_output=c.y("vb"))
    patch = visual.patch_embed.proj
    save(15, "image", pixels=c.x("patch"), weight=patch.weight, bias=patch.bias, ref_output=c.y("patch"))
    pos = (c.y("pos_rows") * c.raw["interpolation_weights"][:, :, None]).sum(1)
    save(16, "image", table=visual.pos_embed.weight, grid=inputs.image_grid_thw, patch=c.y("patch"),
         ref_position=pos, ref_output=c.x("vb"), ref_coordinates=positions)
    save(17, "block0", qkv=c.y("vis_qkv"), cos=cos, sin=sin,
         boundaries=c.modules["vb"][1]["cu_seqlens"], heads=block.attn.num_heads,
         weight=block.attn.proj.weight, bias=block.attn.proj.bias, ref_weights=probs,
         ref_context=c.x("vis_proj"), ref_output=c.y("vis_attn"))
    save(18, "block0", preactivation=c.y("vis_fc1"), out_rows=block.mlp.linear_fc2.weight[ROWS],
         out_bias=block.mlp.linear_fc2.bias[ROWS], ref_hidden=c.x("vis_fc2"),
         ref_output=c.y("vis_mlp")[..., ROWS])
    save(19, "image", x=c.x("merger"), norm_weight=merger.norm.weight, norm_bias=merger.norm.bias,
         preactivation=c.y("merge_fc1"), out_rows=merger.linear_fc2.weight[ROWS],
         out_bias=merger.linear_fc2.bias[ROWS], ref_grouped=c.x("merge_fc1"),
         ref_hidden=c.x("merge_fc2"), ref_output=c.y("merger")[..., ROWS])
    (embeddings, positions), _, _ = c.modules["text_rope"]
    save(20, "image_text", modality=inputs.mm_token_type_ids, grid=inputs.image_grid_thw,
         embeddings=c.y("embedding"), image_features=torch.cat(output.image_outputs.pooler_output),
         ref_embeddings=embeddings, ref_positions=positions, ref_delta=model.model.rope_deltas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    torch.set_num_threads(8)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
    ).eval()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    tokenizer = processor.tokenizer
    image = Image.new("RGB", (128, 128), "#ffffff")
    ImageDraw.Draw(image).rectangle((24, 24, 103, 103), fill="#165dff")
    image.save(ROOT / "sample.png")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = processor(images=image, text=prompt, do_resize=False, return_tensors="pt")

    capture = Capture()
    generated = []
    with torch.inference_mode():
        with ExitStack() as stack:
            listen(capture, stack, model)
            out = model(**inputs, use_cache=True, logits_to_keep=1)
            dump_text(capture, model, "prefill")
            dump_vision(capture, model, inputs, out)
            print(f"prefill: {inputs.input_ids.shape[-1]} tokens", flush=True)
            generated.append(out.logits[0, -1].argmax().item())
            capture.modules.clear()
            capture.raw.clear()
            out = model(input_ids=torch.tensor([generated[-1:]]), cache=out.cache, use_cache=True, logits_to_keep=1)
            dump_text(capture, model, "decode")
            print("decode: first cached token", flush=True)
        eos = model.generation_config.eos_token_id
        stop = {eos} if isinstance(eos, int) else set(eos or [])
        for _ in range(15):
            generated.append(out.logits[0, -1].argmax().item())
            if generated[-1] in stop:
                break
            out = model(input_ids=torch.tensor([generated[-1:]]), cache=out.cache, use_cache=True, logits_to_keep=1)

    meta = {
        "model": str(args.model), "config_sha256": hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest(),
        "model_source_sha256": hashlib.sha256(Path(hf.__file__).read_bytes()).hexdigest(),
        "torch": torch.__version__, "transformers": transformers_version, "numpy": np.__version__,
        "device": "CPU", "compute_dtype": "float32", "attention": "eager",
        "prompt": prompt, "question": QUESTION, "grid_thw": inputs.image_grid_thw.tolist(),
        "input_ids": inputs.input_ids[0].tolist(),
        "token_labels": tokenizer.convert_ids_to_tokens(inputs.input_ids[0].tolist()),
        "generated_ids": generated, "answer": tokenizer.decode(generated, skip_special_tokens=True),
        "tied": model.lm_head.weight.data_ptr() == model.model.language_model.embed_tokens.weight.data_ptr(),
    }
    (ROOT / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"answer: {meta['answer']!r}", flush=True)


if __name__ == "__main__":
    main()
