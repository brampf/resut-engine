"""Research-only Qwen-Image-2.1 captures. Model runs require explicit MPS commands."""
import argparse
from contextlib import ExitStack
from functools import partial
import gc
import hashlib
from importlib.metadata import version
import math
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import threading
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                  HF_TOKEN_PATH=str(ROOT / "build/q1-no-token"), TOKENIZERS_PARALLELISM="false",
                  PYTORCH_ENABLE_MPS_FALLBACK="0")

from accelerate import init_empty_weights
from diffusers import (AutoencoderKLQwenImage21, FlowMatchEulerDiscreteScheduler,
                       QwenImage21Pipeline, QwenImage21Transformer2DModel)
from diffusers.models.transformers import transformer_qwenimage21 as dit
from huggingface_hub.constants import HF_HUB_CACHE
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, Qwen3VLConfig, Qwen3VLForConditionalGeneration

from reference import CASES, STACK, capture, dtype_name, memory, observe_call, tensor_bytes, write_json
from summarize import MARGIN, NORM_FLOOR, fingerprint, load_case, metrics, read_json, verify_exact

MODEL = "qwen-image-2.1"
ASSET_FILE = ROOT / f"docs/specs/{MODEL}-assets.json"
FIXTURE = ROOT / f"tests/fixtures/reference/{MODEL}-inputs.json"
ASSETS = read_json(ASSET_FILE)
SNAPSHOT = Path(HF_HUB_CACHE) / ("models--" + ASSETS["model"].replace("/", "--")) / "snapshots" / ASSETS["revision"]
RUNS = ("bf16", "repeat", "fp32")
STEPS = (0, 10, 20, 30, 39)
GIB = 1024 ** 3
FIRST_MANIFEST = "a84c23e1311e1be4be8f843370d0be7506b2010b4751c65619eebf6d5d2980c2"
FIRST_ORACLE = "dd82f594d91075de5678950a2d4e37725d71ce4c66ebe614049bd2c3cc67be70"
C6 = 'Wide color photograph of a small repair shop seen straight on. A door stands in the middle. At left an adult in a green apron holds a brass bell in both hands. At right an adult in a red coat holds one folded blue umbrella. The two people stand well apart, and both are shown in full from head to feet. There is one wooden stool on each side of the door. A round clock hangs above the door, between the two people. The door is open, and through the doorway a single white bicycle leans against a brick wall. A black cat sleeps on the floor below the left stool. The only writing in the image is the word "REPAIRS" in gold letters on the door. Natural daylight, realistic materials, sharp detail throughout.'
REQUESTS = dict(CASES, repairs=dict(prompt=C6, width=1024, height=1024, seed=8675309),
                native=dict(CASES["pitcher"], width=2048, height=2048))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checksum(x):
    return hashlib.sha256(tensor_bytes(x)).hexdigest()


def verify_assets():
    for name, row in ASSETS["assets"].items():
        path = SNAPSHOT / name
        if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise ValueError(f"Asset mismatch {name}")


def cases(tiny):
    if tiny:
        return {k: dict(REQUESTS[k], width=64, height=32) for k in ("boat", "repairs")}
    return REQUESTS


class Pipeline(QwenImage21Pipeline):
    # Staged parameters can be on meta at rest. Select the execution device explicitly.
    @property
    def _execution_device(self):
        return self.execution


def pipeline(device="cpu", text=None, transformer=None, vae=None):
    processor = AutoProcessor.from_pretrained(SNAPSHOT / "processor", local_files_only=True)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(SNAPSHOT / "scheduler", local_files_only=True)
    pipe = Pipeline(scheduler, vae, text, processor, transformer)
    pipe.execution = torch.device(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def positions(t, h, w):
    return torch.tensor([(i, i, i) for i in range(t)] +
                        [(t, r - h // 2, c - w // 2) for r in range(h) for c in range(w)])


def grid(s):
    # Independent host arithmetic with an explicit binary32 boundary at each operation.
    from ctypes import c_float
    def f(x):
        return c_float(x).value
    e = f(math.exp(.5 + (s - 256) * .4 / 7936))
    gaps = []
    for i in range(40):
        odds = f(f(1 / f((40 - i) / 40)) - 1)
        gaps.append(f(1 - f(e / f(e + odds))))
    factor = f(gaps[-1] / f(.98))
    sigma = [f(1 - f(g / factor)) for g in gaps]
    return torch.tensor(sigma + [0.]), torch.tensor([f(1000 * z) for z in sigma])


def noise(case):
    h, w = case["height"] // 16, case["width"] // 16
    draw = torch.randn((1, 1, 64, h, w), generator=torch.Generator().manual_seed(case["seed"]),
                       dtype=torch.bfloat16)
    return draw.reshape(1, 64, h * w).transpose(1, 2).contiguous()


class Probe(torch.nn.Module):
    """Observe pipeline inputs with zero velocity and no learned parameters."""
    config = type("Config", (), dict(in_channels=64, causal_condition=True))
    transformer_blocks = ()

    def __init__(self):
        super().__init__()
        self.times = []

    def cache_context(self, *_):
        return ExitStack()

    def forward(self, **kw):
        if not self.times:
            self.first = kw
        self.times.append(kw["timestep"])
        return (torch.zeros_like(kw["hidden_states"]),)


def verify_inputs():
    target = ROOT / "build/q1-inputs"
    target.mkdir(exist_ok=True)
    probe = Probe()
    pipe = pipeline(transformer=probe)
    tokenizer = Tokenizer.from_file(str(SNAPSHOT / "processor/tokenizer.json"))
    if pipe._drop_idx != 14:
        raise ValueError("Unexpected system prefix length")
    rows = {}
    for name, case in REQUESTS.items():
        prompt = case["prompt"]
        rendered = ("<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
                    f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
        ids = tokenizer.encode(rendered, add_special_tokens=False).ids
        fields = pipe.processor(text=[pipe.prompt_template_t2i.format(prompt)], padding=True,
                                padding_side="left", return_tensors="pt")
        verify_exact("ids", fields.input_ids, torch.tensor([ids]))
        verify_exact("mask", fields.attention_mask, torch.ones_like(fields.input_ids))
        verify_exact("types", fields.mm_token_type_ids, torch.zeros_like(fields.input_ids))
        t, h, w = len(ids) - 14, case["height"] // 16, case["width"] // 16
        probe.times.clear()
        pipe(prompt_embeds=torch.zeros(1, t, 1, dtype=torch.bfloat16), width=w*16, height=h*16,
             generator=torch.Generator().manual_seed(case["seed"]), output_type="latent")
        kw = probe.first
        sample = noise(case)
        verify_exact("noise", kw["hidden_states"], sample)
        sigma, times = grid(h*w)
        verify_exact("sigmas", pipe.scheduler.sigmas, sigma)
        verify_exact("timesteps", pipe.scheduler.timesteps, times)
        verify_exact("model time", torch.cat(probe.times), times.bfloat16() / 1000)
        coords = positions(t, h, w)
        mask = kw["img_mask"][0]
        verify_exact("slot mask", mask, torch.arange(t+h*w//4) >= t)
        # Index-labelled tables expose the library's exact signed coordinates.
        rope = dit.QwenImage21Rope(10000, [16, 56, 56])
        labels = torch.cat((torch.arange(8192), torch.arange(-1024, 0)))[:, None]
        rope.freqs = [labels] * 3
        actual = rope(kw["img_shapes"][0], mask.repeat_interleave(1 + 3*mask.long()), device="cpu")
        verify_exact("positions", actual, coords)
        rows[name] = dict(inputs=case, token_ids=ids, attention_mask=fields.attention_mask[0].tolist(),
                          position_ids=list(range(len(ids))), retained=t, joint_positions_sha256=checksum(coords),
                          initial_noise_sha256=checksum(sample), sigmas=sigma.tolist(), timesteps=times.tolist(),
                          model_times_bf16=torch.cat(probe.times).tolist())
        if name in ("pear", "boat"):
            (target / f"{MODEL}-{name}.bf16").write_bytes(tensor_bytes(sample))
    write_json(target / FIXTURE.name, dict(model=ASSETS["model"], revision=ASSETS["revision"],
                                          drop=14, cases=rows))
    for path in (target / FIXTURE.name, target / f"{MODEL}-pear.bf16", target / f"{MODEL}-boat.bf16"):
        if path.read_bytes() != (FIXTURE.parent / path.name).read_bytes():
            raise ValueError(f"Input mismatch {path.name}")


def miniature(folder):
    cfg = Qwen3VLConfig.from_pretrained(SNAPSHOT / "text_encoder", local_files_only=True)
    t, v = cfg.text_config, cfg.vision_config
    t.hidden_size, t.intermediate_size = 16, 32
    t.num_attention_heads, t.num_key_value_heads = 4, 1
    v.depth, v.hidden_size, v.intermediate_size = 1, 16, 32
    v.num_heads, v.out_hidden_size, v.deepstack_visual_indexes = 1, 16, []
    Qwen3VLForConditionalGeneration(cfg).bfloat16().save_pretrained(folder / "text_encoder")
    QwenImage21Transformer2DModel(num_layers=2, num_attention_heads=1, context_in_dim=16).bfloat16().save_pretrained(
        folder / "transformer")
    config = read_json(SNAPSHOT / "vae/config.json")
    config.update(base_dim=4, decoder_base_dim=4)
    AutoencoderKLQwenImage21.from_config(config).save_pretrained(folder / "vae")


def stage(folder, device, dtype, text):
    # Allocate only a skeleton. Resolve each named parameter from its own original shard.
    with init_empty_weights():
        if text:
            config = Qwen3VLConfig.from_pretrained(folder, local_files_only=True)
            config.text_config.use_cache = False
            model = Qwen3VLForConditionalGeneration(config)
            model.lm_head = torch.nn.Identity()
            language = model.model.language_model
            language.rotary_emb.to(device)
            blocks = language.layers
            fixed = (language.embed_tokens, language.norm)
        else:
            model = QwenImage21Transformer2DModel.from_config(read_json(folder / "config.json"))
            blocks = model.transformer_blocks
            fixed = tuple(m for m in model.children() if m is not blocks)
    model.eval()
    prefixes = {m: n for n, m in model.named_modules()}
    shards = {}
    for file in folder.glob("*.safetensors"):
        with safe_open(file, framework="pt", device="cpu") as src:
            for name in src.keys():
                if name in shards:
                    raise ValueError(f"Duplicate parameter {name}")
                shards[name] = file

    def load(module, *_):
        with ExitStack() as stack:
            opened = {}
            for key, param in list(module.named_parameters()):
                full = prefixes[module] + "." + key
                file = shards[full]
                if file not in opened:
                    opened[file] = stack.enter_context(safe_open(file, framework="pt", device="cpu"))
                raw = opened[file].get_tensor(full)
                if raw.shape != param.shape or raw.dtype != torch.bfloat16:
                    raise ValueError(f"Wrong source profile {full}")
                parent, _, field = key.rpartition(".")
                value = raw.to(device=device, dtype=dtype, copy=True)
                setattr(module.get_submodule(parent), field, torch.nn.Parameter(value, requires_grad=False))

    def unload(module, *_):
        if device == "mps":
            torch.mps.synchronize()
        module.to_empty(device="meta")

    for module in fixed:
        load(module)
    for block in blocks:
        if text or dtype == torch.float32:
            block.register_forward_pre_hook(load)
            block.register_forward_hook(unload)
        else:
            load(block)
    if not text and model.time_text_embed.time_proj.freqs.dtype != torch.float32:
        raise ValueError("Unexpected time frequency dtype")
    return model


def sample(samples, label, device):
    row = memory() if device == "mps" else dict(process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    samples[label] = row
    if max(row.values()) >= 48 * GIB:
        raise MemoryError(f"48 GiB exceeded at {label}")


def language_attention():
    """Avoid the incorrect implicit causal mask in PyTorch 2.10 MPS BF16 SDPA."""
    original = F.scaled_dot_product_attention

    def attend(query, key, value, **kw):
        if (not kw.get("is_causal") or kw.get("attn_mask") is not None or query.size(-2) != key.size(-2)
                or any(x.dtype != torch.bfloat16 for x in (query, key, value))):
            raise ValueError("Unexpected single-prompt language attention")
        attend.calls += 1
        n = query.size(-2)
        kw["attn_mask"] = torch.ones(n, n, dtype=torch.bool, device="cpu").tril().to(query.device)
        kw["is_causal"] = False
        return original(query, key, value, **kw)

    attend.calls = 0
    return patch.object(F, "scaled_dot_product_attention", attend)


def check_language_attention(device):
    # The mean of the visible values 0,...,i is i/2. Future values must have zero influence.
    q = torch.zeros(1, 32, 37, 128, device=device, dtype=torch.bfloat16)
    ramp = torch.arange(37, dtype=torch.float32).reshape(1, 1, 37, 1).expand(q.shape).contiguous()
    with language_attention():
        actual = F.scaled_dot_product_attention(q, q, ramp.to(q), is_causal=True)
    verify_exact("causal language attention", actual.cpu(), (ramp / 2).bfloat16())


def encode(folder, device, dtype, prompt, record):
    model = stage(folder / "text_encoder", device, dtype, True)
    pipe = pipeline(device, text=model)
    lang = model.model.language_model

    def inputs(_, args, kw):
        record("token_ids", kw["input_ids"])
        record("attention_mask", kw["attention_mask"])

    def rotary(_, args):
        ids = args[1]
        if not torch.equal(ids, ids[:1].expand_as(ids)):
            raise ValueError("Unexpected multimodal positions")
        record("position_ids", ids[0])

    model.register_forward_pre_hook(inputs, with_kwargs=True)
    lang.rotary_emb.register_forward_pre_hook(rotary)
    with ExitStack() as stack:
        attention = stack.enter_context(language_attention()) if device == "mps" and dtype == torch.bfloat16 else None
        result, mask, images = pipe.encode_prompt(prompt=prompt, device=torch.device(device))
        if attention is not None and attention.calls != len(lang.layers):
            raise ValueError("Missing language attention observations")
    if mask is not None or images.any() or lang.rotary_emb.inv_freq.dtype != torch.float32:
        raise ValueError("Unexpected text profile")
    record("text_encoder", result)
    return result


def sliced_attention(limit):
    original = F.scaled_dot_product_attention

    def attend(query, key, value, **kw):
        if query.size(-2) <= limit or kw.get("is_causal") or kw.get("attn_mask") is not None:
            return original(query, key, value, **kw)
        # Only the query axis is partitioned. Each row still sees every key.
        return torch.cat([original(q.contiguous(), key, value, **kw)
                          for q in query.split(limit, dim=-2)], dim=-2)
    return patch.object(F, "scaled_dot_product_attention", attend)


def cpu_rotations(stack, model):
    # Keep complex arithmetic in the installed reference on CPU for both precisions.
    rotation, table = dit.apply_rotary_emb_qwen, model.pos_embed.forward

    def lookup(shapes, mask, device):
        return table(shapes, mask.cpu(), device="cpu")

    def rotate(x, freq, **kw):
        return rotation(x.cpu(), freq, **kw).to(x.device)

    stack.enter_context(patch.object(model.pos_embed, "forward", lookup))
    stack.enter_context(patch.object(dit, "apply_rotary_emb_qwen", rotate))


@torch.no_grad()
def trajectory(root, run, name, tiny):
    start = time.monotonic()
    device = "cpu" if tiny else "mps"
    dtype = torch.float32 if run == "fp32" else torch.bfloat16
    folder = root / "miniature" if tiny else SNAPSHOT
    case = cases(tiny)[name]
    dest = root / run / name
    dest.mkdir()
    data, samples, devices = {}, {}, {}

    def record(key, value):
        if value.device.type != device:
            raise ValueError(f"Unexpected device for {key}")
        capture(data, key, value.contiguous())
        devices[key] = device

    embedding = encode(folder, device, dtype, case["prompt"], record)
    gc.collect()
    if not tiny:
        torch.mps.empty_cache()
    sample(samples, "text", device)
    model = stage(folder / "transformer", device, dtype, False)
    pipe = pipeline(device, transformer=model)
    index = 0

    def prediction(_, args, kw, out):
        if kw["kv_cache_mode"] != ("extract" if index == 0 else "cached") or kw["encoder_hidden_states_mask"] is not None:
            raise ValueError("Unexpected prefix policy")
        if index in STEPS:
            x = kw["hidden_states"]
            if index == 0:
                record("initial_noise", x)
                record("slot_mask", kw["img_mask"])
                record("image_shape", torch.tensor(kw["img_shapes"][0], device=device))
            record(f"denoiser_input_{index:02}", x)
            record(f"conditioning_{index:02}", kw["encoder_hidden_states"])
            record(f"model_time_{index:02}", kw["timestep"])
            record(f"denoiser_{index:02}", out[0][:, -x.size(1):])

    def update(args, _, result):
        nonlocal index
        if index in STEPS:
            record(f"velocity_{index:02}", args[0])
            record(f"scheduler_time_{index:02}", args[1].reshape(1))
            record(f"scheduler_input_{index:02}", args[2])
            record(f"scheduler_{index:02}", result[0])
        sample(samples, f"step_{index:02}", device)
        index += 1
        if not tiny:
            print(run, name, index, round(time.monotonic() - start, 2), flush=True)

    kwargs = dict(generator=torch.Generator().manual_seed(case["seed"]))
    if run == "fp32":
        primary = root / "bf16" / name
        if digest(primary / "tensors.safetensors") != read_json(primary / "run.json")["tensor_file_sha256"]:
            raise ValueError("Primary capture changed")
        with safe_open(root / "bf16" / name / "tensors.safetensors", framework="pt") as src:
            kwargs = dict(latents=src.get_tensor("initial_noise").float())
    with ExitStack() as stack:
        stack.callback(model.register_forward_hook(prediction, with_kwargs=True).remove)
        observe_call(stack, pipe.scheduler, "step", update)
        cpu_rotations(stack, model)
        stack.enter_context(sliced_attention(4 if tiny else 256))
        pipe(prompt_embeds=embedding, width=case["width"], height=case["height"], output_type="latent", **kwargs)
    if index != 40:
        raise ValueError("Expected 40 solver steps")
    record("sigmas", pipe.scheduler.sigmas)
    record("timesteps", pipe.scheduler.timesteps)
    t = embedding.size(1)
    coords = positions(t, case["height"] // 16, case["width"] // 16)
    capture(data, "joint_positions", coords)
    devices["joint_positions"] = "cpu"
    save_file(data, dest / "trajectory.safetensors")
    write_json(dest / "trajectory.json", dict(wall_seconds=time.monotonic()-start, memory_samples=samples,
               observed_devices=devices, sha256=digest(dest / "trajectory.safetensors")))


def bounded_convolutions(rows):
    # Bound CPU im2col memory without tiling the network or changing any receptive field.
    original = torch.nn.Conv2d._conv_forward

    def apply(layer, x, weight, bias):
        if x.size(2) <= rows or layer.kernel_size == (1, 1):
            return original(layer, x, weight, bias)
        if layer.kernel_size != (3, 3) or layer.stride != (1, 1) or layer.dilation != (1, 1):
            raise ValueError("Unexpected decoder convolution")
        ph, pw = layer.padding
        height, width = x.size(2) + 2*ph - 2, x.size(3) + 2*pw - 2
        y = x.new_empty((x.size(0), weight.size(0), height, width))
        for lo in range(0, height, rows):
            hi = min(height, lo + rows)
            a, b = lo - ph, hi + 2 - ph
            band = x[:, :, max(a, 0):b]
            band = F.pad(band, (pw, pw, max(0, -a), max(0, b - x.size(2))))
            y[:, :, lo:hi] = F.conv2d(band, weight, bias)
        return y
    return patch.object(torch.nn.Conv2d, "_conv_forward", apply)


@torch.no_grad()
def decode(root, run, name, tiny):
    from safetensors.torch import load_file
    start = time.monotonic()
    dest = root / run / name
    receipt = read_json(dest / "trajectory.json")
    if digest(dest / "trajectory.safetensors") != receipt["sha256"]:
        raise ValueError("Trajectory changed")
    data = load_file(dest / "trajectory.safetensors")
    case = cases(tiny)[name]
    folder = (root / "miniature" if tiny else SNAPSHOT) / "vae"
    vae = AutoencoderKLQwenImage21.from_pretrained(folder, local_files_only=True, torch_dtype=torch.float32).eval()
    pipe = pipeline(vae=vae)
    z = pipe._unpack_latents(data["scheduler_39"], case["height"], case["width"], 16).float()
    def channel(key):
        return torch.tensor(getattr(vae.config, key)).view(1, 64, 1, 1, 1)
    z = z * channel("latents_std") + channel("latents_mean")

    # There is no future frame. Suppress the decoder's retention of full-resolution history.
    def single(_, args, kw):
        return args, dict(kw, feat_cache=None)

    def peak(label, *_):
        sample(receipt["memory_samples"], label, "cpu")

    with ExitStack() as stack:
        stack.callback(vae.decoder.register_forward_pre_hook(single, with_kwargs=True).remove)
        for i, block in enumerate(vae.decoder.up_blocks):
            stack.callback(block.register_forward_hook(partial(peak, f"up_{i}")).remove)
        stack.enter_context(bounded_convolutions(8 if tiny else 32))
        stack.enter_context(sliced_attention(4 if tiny else 256))
        raw = vae.decode(z, return_dict=False)[0][:, :, 0]
    rgba = torch.from_numpy(pipe.image_processor.postprocess(raw, output_type="np"))
    for key, value in (("vae_input", z), ("vae_decode", raw), ("final_image", rgba[..., :3])):
        capture(data, key, value)
        receipt["observed_devices"][key] = value.device.type
    validate(name, case, run, data, tiny)
    save_file(data, dest / "tensors.safetensors")
    Image.fromarray((data["final_image"][0].numpy() * 255).round().astype("uint8")).save(dest / "image.png")
    peak("decode")
    receipt.update(inputs=case, steps=40, guidance_active=False, guidance_scale=1.0,
                   decoder_seconds=time.monotonic()-start, tensor_file_sha256=digest(dest / "tensors.safetensors"),
                   image_sha256=digest(dest / "image.png"))
    write_json(dest / "run.json", receipt)


def teacher_forced():
    checks = dict(text_encoder=dict(input_ids="token_ids", attention_mask="attention_mask", position_ids="position_ids"),
                  vae_decode=dict(latent="vae_input"))
    for i in STEPS:
        checks[f"denoiser_{i:02}"] = dict(hidden_states=f"denoiser_input_{i:02}",
            encoder_hidden_states=f"conditioning_{i:02}", model_time=f"model_time_{i:02}",
            img_mask="slot_mask", img_shapes="image_shape", positions="joint_positions")
        checks[f"scheduler_{i:02}"] = dict(sample=f"scheduler_input_{i:02}", velocity=f"velocity_{i:02}",
            time=f"scheduler_time_{i:02}", sigmas="sigmas", timesteps="timesteps")
    return {k: dict(inputs=v, expected=k, **({"step_index": int(k[-2:])} if k.startswith("scheduler") else {}))
            for k, v in checks.items()}


def validate(name, case, run, data, tiny):
    row = read_json(FIXTURE)["cases"][name]
    h, w, t = case["height"] // 16, case["width"] // 16, row["retained"]
    dtype = torch.float32 if run == "fp32" else torch.bfloat16
    shape = (1, h*w, 64)
    for k in ("token_ids", "attention_mask", "position_ids"):
        verify_exact(k, data[k], torch.tensor([row[k]]))
    verify_exact("shape", data["image_shape"], torch.tensor([[1, h, w]]))
    verify_exact("positions", data["joint_positions"], positions(t, h, w))
    verify_exact("slots", data["slot_mask"], (torch.arange(t+h*w//4) >= t)[None])
    verify_exact("noise", data["initial_noise"], noise(case).to(dtype))
    sigma, times = grid(h*w)
    verify_exact("sigma", data["sigmas"], sigma)
    verify_exact("schedule", data["timesteps"], times)
    model_times = times.to(dtype) / 1000
    expected = {"text_encoder": ((1, t, 16 if tiny else 4096), dtype),
                "vae_input": ((1, 64, 1, h, w), torch.float32),
                "vae_decode": ((1, 4, h*16, w*16), torch.float32),
                "final_image": ((1, h*16, w*16, 3), torch.float32)}
    for i in STEPS:
        def at(key):
            return data[f"{key}_{i:02}"]
        for key in ("denoiser", "scheduler", "scheduler_input", "velocity"):
            expected[f"{key}_{i:02}"] = (shape, dtype)
        verify_exact("model time", at("model_time"), model_times[i:i+1])
        verify_exact("time", at("scheduler_time"), times[i:i+1])
        verify_exact("sample", at("denoiser_input"), at("scheduler_input"))
        verify_exact("conditioning", at("conditioning"), data["text_encoder"])
        verify_exact("velocity", at("velocity"), at("denoiser"))
        if tiny:
            delta = sigma[i+1] - sigma[i]
            result = at("scheduler_input").float() + delta.to(dtype) * at("velocity")
            verify_exact("Euler", at("scheduler"), result.to(dtype))
    verify_exact("first", data["scheduler_input_00"], data["initial_noise"])
    for k, (dims, kind) in expected.items():
        if data[k].shape != dims or data[k].dtype != kind:
            raise ValueError(f"{k}: {data[k].shape}, {data[k].dtype}, expected {dims}, {kind}")
    if any(not x.isfinite().all() for x in data.values()):
        raise ValueError("Nonfinite observation")
    cfg = read_json(SNAPSHOT / "vae/config.json")
    latent = data["scheduler_39"].float() * torch.tensor(cfg["latents_std"]) + torch.tensor(cfg["latents_mean"])
    verify_exact("latent", data["vae_input"], latent.transpose(1, 2).reshape(1, 64, 1, h, w))
    rgb = data["final_image"]
    verify_exact("RGB", rgb, (data["vae_decode"][:, :3].permute(0, 2, 3, 1) / 2 + .5).clamp(0, 1))
    if rgb.min() < 0 or rgb.max() > 1 or rgb.min() == rgb.max():
        raise ValueError("Invalid image")


def profile(run):
    model = "float32" if run == "fp32" else "bfloat16"
    return dict(text_encoder=model, transformer=model, vae="float32")


def environment(run, tiny):
    return dict(model_id=ASSETS["model"], revision=ASSETS["revision"], device="cpu" if tiny else "mps",
                parameter_dtypes=profile(run), decoder_device="cpu", rotary_device="cpu",
                language_sdpa="native" if tiny or run == "fp32" else "bfloat16_explicit_causal_mask",
                model_tier=not tiny, mps_allocator_cap_bytes=None if tiny else 32*GIB,
                packages={k: version(k) for k in (*STACK, "torchvision")}, macos_version=platform.mac_ver()[0],
                arch=platform.machine(), torch_revision=torch.version.git_version, python=platform.python_version(),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(), oracle_sha256=digest(Path(__file__)),
                assets_sha256=digest(ASSET_FILE), inputs_sha256=digest(FIXTURE),
                tools={k:digest(Path(__file__).with_name(k)) for k in ("reference.py","summarize.py","requirements-q1.txt")})


def verify_witness(root, manifest):
    """Only the unchanged FP32 pass from the reviewed attempt can cross oracle versions."""
    if digest(manifest) != FIRST_MANIFEST:
        raise ValueError("Unknown attempt 1 manifest")
    files = {k: v for k, v in read_json(manifest).items() if k.startswith("fp32/")}
    if set(files) != {p.relative_to(root).as_posix() for p in (root / "fp32").rglob("*") if p.is_file()}:
        raise ValueError("Unexpected FP32 evidence set")
    for key, row in files.items():
        path = root / key
        if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise ValueError(f"Witness file changed: {key}")


def summarize(root, tiny=False):
    environments = {run: read_json(root / run / "environment.json") for run in RUNS}
    base = environments["bf16"]
    if base != environment("bf16", tiny):
        raise ValueError("Different capture environment")
    source = root / "fp32-source-manifest.json"
    if not tiny and source.exists():
        verify_witness(root, source)
    for run, env in environments.items():
        expected = environment(run, tiny)
        if run == "fp32" and not tiny and source.exists():
            expected["oracle_sha256"] = FIRST_ORACLE
            del expected["language_sdpa"]
        if env != expected or not env["deterministic_algorithms"]:
            raise ValueError(f"Inconsistent environment for {run}")
    checks = teacher_forced()
    manifest = dict(environment=base, teacher_forced=checks, reference_profile=profile("bf16"), cases={})
    if not tiny and source.exists():
        manifest["fp32_source"] = dict(oracle_sha256=FIRST_ORACLE, manifest_sha256=FIRST_MANIFEST)
    results, proposal = {}, {}
    for name, case in cases(tiny).items():
        obs, runs = {}, {}
        for run in RUNS:
            t, receipt = load_case(root / run, name)
            validate(name, case, run, t, tiny)
            if receipt["sha256"] != digest(root / run / name / "trajectory.safetensors"):
                raise ValueError(f"Trajectory checksum mismatch for {run}/{name}")
            if (receipt["inputs"] != case or receipt["steps"] != 40 or receipt["guidance_active"]
                    or receipt["guidance_scale"] != 1.0
                    or receipt["image_sha256"] != digest(root / run / name / "image.png")):
                raise ValueError(f"Invalid receipt for {run}/{name}")
            expected = {key: ("cpu" if tiny or key in ("joint_positions", "vae_input", "vae_decode", "final_image") else "mps") for key in t}
            if receipt["observed_devices"] != expected:
                raise ValueError(f"Device mismatch for {run}/{name}")
            obs[run], runs[run] = t, receipt
        a, b, w = (obs[r] for r in RUNS)
        if a.keys() != b.keys() or a.keys() != w.keys():
            raise ValueError("Observation sets differ")
        verify_exact("shared noise", a["initial_noise"].float(), w["initial_noise"])
        stages, distances, limits = {}, {}, {}
        for key, value in a.items():
            entry = dict(dtype=dtype_name(value), shape=list(value.shape), witness_dtype=dtype_name(w[key]),
                         sha256=hashlib.sha256(tensor_bytes(value)).hexdigest())
            if key in checks or key == "final_image":
                axis = 1 if key == "vae_decode" else -1
                entry.update(fingerprint(value, axis))
                distances[key] = dict(repeat=metrics(b[key], value, axis), witness=metrics(value, w[key], axis))
                limits[key] = {k: v * MARGIN for k, v in distances[key]["witness"].items()}
            elif not key.startswith(("velocity_", "scheduler_input_", "denoiser_input_", "conditioning_", "vae_input")):
                verify_exact(key, value, b[key])
            stages[key] = entry
        for check in checks.values():
            for member in [*check["inputs"].values(), check["expected"]]:
                if member not in stages:
                    raise ValueError(f"Missing observation {member}")
        manifest["cases"][name] = dict(inputs=case, stages=stages, steps=40, guidance_active=False,
            guidance_scale=1.0, reference_tensor_file=f"{MODEL}/bf16/{name}/tensors.safetensors",
            reference_tensor_file_sha256=runs["bf16"]["tensor_file_sha256"])
        results[name] = dict(metrics=distances, runs=runs)
        proposal[name] = limits
    write_json(root / "fixtures.json", manifest)
    write_json(root / "measurements.json", dict(environments=environments, cases=results))
    write_json(root / "proposal.json", dict(status="proposed", model=MODEL, multiplier=MARGIN,
               channel_norm_floor=NORM_FLOOR, trajectory=proposal, teacher_forced="pending"))
    write_json(root / "manifest.json", {p.relative_to(root).as_posix(): dict(bytes=p.stat().st_size, sha256=digest(p))
               for p in sorted(root.rglob("*")) if p.is_file() and p.name != "manifest.json"})


def run_suite(root, run, tiny):
    directory = root / run
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "environment.json", environment(run, tiny))
    for name in cases(tiny):
        for part in ("trajectory", "decode"):
            if tiny:
                (trajectory if part == "trajectory" else decode)(root, run, name, True)
            else:
                subprocess.run(["/usr/bin/time", "-l", sys.executable, str(Path(__file__).resolve()), run,
                                "--out", str(root.parent), "--worker", part, name], check=True)


@torch.no_grad()
def check_staging(root):
    # Compare against ordinary loaders and the unsliced, unmodified pipeline on the same tiny weights.
    folder = root / "miniature"
    for run in ("bf16", "fp32"):
        dtype = getattr(torch, profile(run)["transformer"])
        text = Qwen3VLForConditionalGeneration.from_pretrained(folder / "text_encoder", dtype=dtype,
                                                               local_files_only=True).eval()
        net = QwenImage21Transformer2DModel.from_pretrained(folder / "transformer", torch_dtype=dtype,
                                                            local_files_only=True).eval()
        vae = AutoencoderKLQwenImage21.from_pretrained(folder / "vae", torch_dtype=torch.float32,
                                                      local_files_only=True).eval()
        pipe = pipeline(text=text, transformer=net, vae=vae)
        for name, case in cases(True).items():
            data, _ = load_case(root / run, name)
            tap = []
            handle = text.model.language_model.norm.register_forward_pre_hook(lambda m, args: tap.append(args[0]))
            embedding, _, _ = pipe.encode_prompt(case["prompt"], device=torch.device("cpu"))
            handle.remove()
            verify_exact("pre-norm tap", embedding, tap[0][:, 14:])
            verify_exact("staged text", data["text_encoder"], embedding)
            raw = vae.decode(data["vae_input"]).sample[:, :, 0]
            verify_exact("single-frame decode", data["vae_decode"], raw)
            for i in STEPS:
                result = net(hidden_states=data[f"denoiser_input_{i:02}"], timestep=data[f"model_time_{i:02}"],
                             img_shapes=[[(1, 2, 4)]], img_mask=data["slot_mask"], encoder_hidden_states=embedding)
                torch.testing.assert_close(result[0][:, -8:], data[f"denoiser_{i:02}"], rtol=0, atol=1e-6)
            kwargs = (dict(generator=torch.Generator().manual_seed(case["seed"])) if run == "bf16"
                      else dict(latents=data["initial_noise"]))
            rgba = pipe(prompt=case["prompt"], width=64, height=32, output_type="np", **kwargs).images
            torch.testing.assert_close(torch.from_numpy(rgba[..., :3]), data["final_image"], rtol=0, atol=1e-5)


def guard_worker():
    # A sampled early stop, independent of the MPS allocator limit. Audit physical peak separately.
    while True:
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >= 44 * GIB:
            print("Worker RSS reached the 44 GiB stop threshold", file=sys.stderr, flush=True)
            os._exit(77)
        time.sleep(.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "self-test", "reuse-fp32", *RUNS, "summarize"))
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/q1")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    torch.set_num_threads(1 if args.action == "self-test" else 8)
    torch.use_deterministic_algorithms(True)
    root = args.out / MODEL
    if args.worker:
        part, name = args.worker
        if args.action not in RUNS or name not in REQUESTS or part not in ("trajectory", "decode"):
            parser.error("Unexpected worker request")
        if environment(args.action, False) != read_json(root / args.action / "environment.json"):
            raise ValueError("Environment changed")
        threading.Thread(target=guard_worker, daemon=True).start()
        if part == "trajectory":
            if not torch.backends.mps.is_available():
                raise RuntimeError("Reference MPS device required")
            torch.mps.set_per_process_memory_fraction(32 * GIB / torch.mps.recommended_max_memory())
            if args.action != "fp32":
                check_language_attention("mps")
            trajectory(root, args.action, name, False)
        else:
            decode(root, args.action, name, False)
        return
    if args.action == "self-test":
        check_language_attention("cpu")
        root = Path(tempfile.mkdtemp(prefix="q1-test-", dir=ROOT / "build")) / MODEL
        torch.random.default_generator.manual_seed(29)
        miniature(root / "miniature")
        for run in RUNS:
            run_suite(root, run, True)
        check_staging(root)
        summarize(root, True)
        for case in read_json(root / "measurements.json")["cases"].values():
            if any(any(stage["repeat"].values()) for stage in case["metrics"].values()):
                raise ValueError("Miniature repeat changed")
    elif args.action == "reuse-fp32":
        prior = ROOT / "artifacts/q1-attempt1" / MODEL
        verify_witness(prior, prior / "manifest.json")
        shutil.copytree(prior / "fp32", root / "fp32")
        shutil.copyfile(prior / "manifest.json", root / "fp32-source-manifest.json")
        verify_witness(root, root / "fp32-source-manifest.json")
    elif args.action == "summarize":
        summarize(root)
    else:
        verify_assets()
        verify_inputs()
        if args.action in RUNS:
            run_suite(root, args.action, False)
    print(f"{args.action} complete")


if __name__ == "__main__":
    main()
