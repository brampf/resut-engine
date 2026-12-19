"""Offline FLUX 3 Image Klein measurements. Only explicit precision runs use MPS."""
import argparse
from contextlib import ExitStack
import gc
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

os.environ["HF_TOKEN_PATH"] = str(Path(__file__).resolve().parents[2] / "build/n1-no-token")
os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                  HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
                  PYTORCH_ENABLE_MPS_FALLBACK="0")

import torch
from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux3Transformer2DModel
from diffusers.modular_pipelines.flux3.before_denoise import (
    Flux3DistilledTextRoPEInputsStep, Flux3PrepareLatentsStep, Flux3SetTimestepsStep,
)
from diffusers.modular_pipelines.flux3.decoders import Flux3DecodeStep
from diffusers.modular_pipelines.flux3.encoders import Flux3DistilledTextEncoderStep
from diffusers.modular_pipelines.flux3.image_processor import Flux3ImageProcessor
from diffusers.modular_pipelines.flux3.modular_blocks_flux3_distilled import Flux3DistilledCoreDenoiseStep
from diffusers.modular_pipelines.modular_pipeline import PipelineState
from huggingface_hub.constants import HF_HUB_CACHE
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoProcessor, Qwen3VLConfig, Qwen3VLForConditionalGeneration

from reference import CASES, STACK, capture, dtype_name, memory, observe_call, tensor_bytes, write_json
from summarize import MARGIN, NORM_FLOOR, fingerprint, load_case, metrics, read_json, verify_exact

MODEL = "flux3-image-klein"
ROOT = Path(__file__).resolve().parents[2]
ASSETS = read_json(ROOT / "docs/specs/flux3-image-klein-assets.json")
INPUTS = read_json(ROOT / "tests/fixtures/reference/flux3-image-klein-inputs.json")
SNAPSHOT = Path(HF_HUB_CACHE) / ("models--" + ASSETS["model"].replace("/", "--")) / "snapshots" / ASSETS["revision"]
STEPS = (0, 4, 8, 12, 15)
RUNS = ("bf16", "repeat", "fp32")
COMPONENTS = ("text_encoder", "transformer", "vae")
GIB = 1024 ** 3


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_assets():
    for key in ("model", "revision"):
        if ASSETS[key] != INPUTS[key]:
            raise ValueError(f"Fixture {key} mismatch")
    for name, row in ASSETS["assets"].items():
        path = SNAPSHOT / name
        if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise ValueError(f"Asset mismatch: {name}")


class TokenProbe:
    """Observe the text block's actual inputs without loading any weights."""
    dtype = torch.bfloat16

    def __call__(self, **kwargs):
        self.inputs = kwargs
        shape = (*kwargs["input_ids"].shape, 1)
        return SimpleNamespace(hidden_states=[torch.full(shape, float(i)) for i in range(37)])


def verify_inputs():
    target = ROOT / "build/n1-inputs"
    target.mkdir(exist_ok=True)
    c = SimpleNamespace(_execution_device=torch.device("cpu"), text_encoder=TokenProbe(),
                        tokenizer=AutoProcessor.from_pretrained(SNAPSHOT / "text_encoder", local_files_only=True),
                        vae_scale_factor=8, num_channels_latents=128,
                        scheduler=FlowMatchEulerDiscreteScheduler(shift=6.93))
    for key, case in CASES.items():
        if INPUTS["cases"][key]["inputs"] != case:
            raise ValueError(f"G3a input changed for {key}")
    rows = {}
    for name, case in cases(False).items():
        state = PipelineState(dict(prompt=case["prompt"], width=case["width"], height=case["height"],
                                   batch_size=1, dtype=torch.bfloat16,
                                   generator=torch.Generator().manual_seed(case["seed"])))
        Flux3DistilledTextEncoderStep()(c, state)
        Flux3PrepareLatentsStep()(c, state)
        Flux3DistilledTextRoPEInputsStep()(c, state)
        Flux3SetTimestepsStep(num_inference_steps=16)(c, state)
        if state.prompt_embeds[0, 0].tolist() != list(range(4, 33, 4)):
            raise ValueError("Unexpected conditioning taps")
        fields = c.text_encoder.inputs
        rows[name] = dict(inputs=case, token_ids=fields["input_ids"][0].tolist(),
                          attention_mask=fields["attention_mask"][0].tolist(),
                          position_ids=fields["position_ids"][0].tolist())
        for key, tensor in (("text_positions", state.txt_ids), ("image_positions", state.img_ids),
                            ("initial_noise", state.latents)):
            rows[name][key + "_sha256"] = hashlib.sha256(tensor_bytes(tensor)).hexdigest()
        if name in ("pear", "boat"):
            filename = f"{MODEL}-{name}-noise.bin"
            (target / filename).write_bytes(tensor_bytes(state.latents))
            if digest(target / filename) != digest(ROOT / "tests/fixtures/reference" / filename):
                raise ValueError(f"{name} noise changed")
        schedule = dict(timesteps=state.timesteps.tolist(), sigmas=c.scheduler.sigmas.tolist(),
                        model_times_bf16=(state.timesteps / 1000).bfloat16().tolist() + [0.0])
        if any(INPUTS[key] != value for key, value in schedule.items()):
            raise ValueError("Schedule changed")
    result = dict(model=ASSETS["model"], revision=ASSETS["revision"], cases=rows,
                  method="docs/validation/N1-flux3-reference.md", **schedule)
    write_json(target / f"{MODEL}-inputs.json", result)
    if result != INPUTS:
        raise ValueError("Input fixtures changed")


def miniature(component):
    # Preserve the tokenizer, tap indices, head rotation conventions and packing factor.
    if component == "text_encoder":
        cfg = Qwen3VLConfig.from_pretrained(SNAPSHOT / component, local_files_only=True)
        text, vision = cfg.text_config, cfg.vision_config
        text.hidden_size, text.intermediate_size = 16, 32
        text.num_attention_heads, text.num_key_value_heads = 4, 1
        vision.depth, vision.hidden_size, vision.intermediate_size = 1, 16, 32
        vision.num_heads, vision.out_hidden_size, vision.deepstack_visual_indexes = 1, 16, []
        return Qwen3VLForConditionalGeneration(cfg)
    if component == "transformer":
        return Flux3Transformer2DModel(num_layers=1, num_single_layers=1, num_attention_heads=1,
                                       attention_head_dim=32, axes_dims_rope=(8,) * 4,
                                       joint_attention_dim=128, flow_map=True)
    return AutoencoderKLFlux2(block_out_channels=(8, 8, 16, 16), norm_num_groups=4, layers_per_block=1)


def component_model(component, dtype, device, folder):
    if component == "text_encoder":
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            folder, dtype=torch.bfloat16, local_files_only=True, use_safetensors=True,
            attn_implementation="sdpa")
    else:
        cls = Flux3Transformer2DModel if component == "transformer" else AutoencoderKLFlux2
        model = cls.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                    low_cpu_mem_usage=True, torch_dtype=(
                                        torch.float32 if component == "vae" else torch.bfloat16))
    # Keep the loader's FP32 exceptions. Only the witness promotes the whole component.
    model.to(device=device, **({"dtype": dtype} if dtype == torch.float32 and component != "vae" else {})).eval()
    for name, param in model.named_parameters():
        expected = dtype
        if component == "transformer" and name.endswith((".norm_q.weight", ".norm_k.weight")):
            expected = torch.float32
        if param.dtype != expected or param.device.type != device:
            raise RuntimeError(f"Unexpected {component}/{name} profile: {param.dtype} on {param.device}")
    if component == "text_encoder" and model.model.language_model.rotary_emb.inv_freq.dtype != torch.float32:
        raise RuntimeError("Unexpected Qwen rotary frequency precision")
    return model


def measure(component, model, state, tensors, devices, samples, device):
    def record(name, value):
        if value.device.type != device:
            raise RuntimeError(f"{name} unexpectedly on {value.device}")
        capture(tensors, name, value.clone(memory_format=torch.contiguous_format) if value.numel() == 1 else value)
        devices[name] = value.device.type

    def sample(name):
        if device == "mps":
            samples[name] = memory()
            if max(samples[name].values()) >= 48 * GIB:
                raise MemoryError(f"48 GiB exceeded at {name}")

    def text_inputs(_module, _args, kwargs):
        for key, name in (("input_ids", "token_ids"), ("attention_mask", "attention_mask"),
                          ("position_ids", "position_ids")):
            record(name, kwargs[key])

    def prediction(_module, _args, kwargs, output):
        if index not in STEPS:
            return
        if index == 0:
            record("initial_noise", kwargs["hidden_states"])
            record("image_positions", kwargs["img_ids"])
            record("text_positions", kwargs["txt_ids"])
        for key in ("hidden_states", "encoder_hidden_states", "txt_ids", "img_ids"):
            record(f"denoiser_input_{key}_{index:02}", kwargs[key])
        record(f"model_time_{index:02}", kwargs["timestep"])
        record(f"target_time_{index:02}", kwargs["target_timestep"])
        record(f"denoiser_{index:02}", output[0])

    def update(args, _kwargs, output):
        nonlocal index
        if index in STEPS:
            record(f"velocity_{index:02}", args[0])
            record(f"scheduler_time_{index:02}", args[1].reshape(1))
            record(f"scheduler_input_{index:02}", args[2])
            record(f"scheduler_{index:02}", output[0])
        sample(f"step_{index:02}")
        index += 1

    def decode(args, _kwargs, output):
        record("vae_input", args[0])
        record("vae_decode", output[0])

    c = SimpleNamespace(_execution_device=torch.device(device), vae_scale_factor=8,
                        num_channels_latents=128, **{component: model})
    sample(component + "_loaded")
    with ExitStack() as stack:
        if component == "text_encoder":
            c.tokenizer = AutoProcessor.from_pretrained(SNAPSHOT / component, local_files_only=True)
            stack.callback(model.register_forward_pre_hook(text_inputs, with_kwargs=True).remove)
            Flux3DistilledTextEncoderStep()(c, state)
            record("text_encoder", state.prompt_embeds)
        elif component == "transformer":
            index = 0
            c.scheduler = FlowMatchEulerDiscreteScheduler(shift=6.93)
            stack.callback(model.register_forward_hook(prediction, with_kwargs=True).remove)
            observe_call(stack, c.scheduler, "step", update)
            Flux3DistilledCoreDenoiseStep()(c, state)
            if index != 16:
                raise ValueError(f"Expected 16 updates, observed {index}")
            record("timesteps", c.scheduler.timesteps)
            record("sigmas", c.scheduler.sigmas)
        else:
            c.image_processor = Flux3ImageProcessor()
            observe_call(stack, model, "decode", decode)
            Flux3DecodeStep()(c, state)
            capture(tensors, "final_image", torch.from_numpy(state.images))
            devices["final_image"] = "cpu"
    sample(component + "_done")


def cases(tiny):
    if tiny:
        return {name: dict(INPUTS["cases"][name]["inputs"], width=48, height=32)
                for name in ("boat", "repairs")}
    return {name: row["inputs"] for name, row in INPUTS["cases"].items()}


def profile(run):
    return {key: "float32" if key == "vae" or run == "fp32" else "bfloat16" for key in COMPONENTS}


def environment(run, tiny):
    device = "cpu" if tiny else "mps"
    return {
        "mps_recommended_max_bytes": None if tiny else torch.mps.recommended_max_memory(),
        "model_tier": not tiny, "mps_allocator_cap_bytes": None if tiny else 37 * GIB,
        "model_id": ASSETS["model"], "revision": ASSETS["revision"], "device": device,
        "parameter_dtypes": profile(run), "transformer_qk_gains": "float32", "packages": {k: version(k) for k in (*STACK, "torchvision")},
        "macos_version": platform.mac_ver()[0], "arch": platform.machine(),
        "torch_revision": torch.version.git_version, "python": platform.python_version(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "oracle_sha256": digest(Path(__file__)), "assets_sha256": digest(ROOT / "docs/specs/flux3-image-klein-assets.json"),
    }


def run_suite(root, run, tiny=False):
    directory = root / run
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "environment.json", environment(run, tiny))
    for name in cases(tiny):
        if run == "fp32":
            # A process boundary releases Metal resources retained across sequence shapes.
            command = [sys.executable, str(Path(__file__).resolve()), "self-test" if tiny else "fp32",
                       "--out", str(root.parent), "--fp32-case", name]
            if not tiny:
                command = ["/usr/bin/time", "-l", *command]
            subprocess.run(command, check=True)
        else:
            run_case(root, run, name, tiny)


@torch.no_grad()
def run_case(root, run, name, tiny):
    device = "cpu" if tiny else "mps"
    directory = root / run
    case = cases(tiny)[name]
    start = time.monotonic()
    tensors, devices, samples = {}, {}, {}
    state = PipelineState(dict(prompt=case["prompt"], width=case["width"], height=case["height"],
                               output_type="np", num_inference_steps=16, num_images_per_prompt=1,
                               generator=torch.Generator(device="cpu").manual_seed(case["seed"])))
    if run == "fp32":
        baseline, _ = load_case(root / "bf16", name)
        state.set("latents", baseline["initial_noise"].float().transpose(1, 2).reshape(
            1, 128, case["height"] // 16, case["width"] // 16).contiguous())
        del baseline
    for component in COMPONENTS:
        print(run, name, component, flush=True)
        folder = (root / "miniature" if tiny else SNAPSHOT) / component
        model = component_model(component, getattr(torch, profile(run)[component]), device, folder)
        measure(component, model, state, tensors, devices, samples, device)
        del model
        gc.collect()
        if not tiny:
            torch.mps.synchronize()
            torch.mps.empty_cache()
    del state
    validate(name, case, run, tensors, tiny)
    folder = directory / name
    folder.mkdir()
    save_file(tensors, folder / "tensors.safetensors")
    Image.fromarray((tensors["final_image"][0].numpy() * 255).round().astype("uint8")).save(folder / "image.png")
    write_json(folder / "run.json", {
        "inputs": case, "steps": 16, "guidance_scale": None, "guidance_active": False,
        "observed_devices": devices, "memory_samples": samples, "wall_seconds": time.monotonic() - start,
        "tensor_file_sha256": digest(folder / "tensors.safetensors"), "image_sha256": digest(folder / "image.png"),
    })
    del tensors


def teacher_forced():
    checks = {
        "text_encoder": {"input_ids": "token_ids", "attention_mask": "attention_mask", "position_ids": "position_ids"},
        "vae_decode": {"latent": "vae_input"},
    }
    for i in STEPS:
        keys = ("hidden_states", "encoder_hidden_states", "img_ids", "txt_ids")
        checks[f"denoiser_{i:02}"] = {**{k: f"denoiser_input_{k}_{i:02}" for k in keys},
                                      "model_time": f"model_time_{i:02}", "target_time": f"target_time_{i:02}"}
        checks[f"scheduler_{i:02}"] = dict(sample=f"scheduler_input_{i:02}", velocity=f"velocity_{i:02}",
                                            time=f"scheduler_time_{i:02}", sigmas="sigmas", timesteps="timesteps")
    return {k: dict(inputs=v, expected=k, **({"step_index": int(k[-2:])} if k.startswith("scheduler") else {}))
            for k, v in checks.items()}


def validate(name, case, run, data, tiny):
    ref = INPUTS["cases"][name]
    h, w = case["height"], case["width"]
    tokens = len(ref["token_ids"])
    shape = (1, h * w // 256, 128)
    dtype = getattr(torch, profile(run)["transformer"])
    expected = {"text_encoder": ((1, tokens, 128 if tiny else 20480), dtype),
                "initial_noise": (shape, dtype), "vae_input": ((1, 32, h // 8, w // 8), torch.float32),
                "vae_decode": ((1, 3, h, w), torch.float32), "final_image": ((1, h, w, 3), torch.float32)}
    for k in ("token_ids", "attention_mask", "position_ids"):
        verify_exact(k, data[k], torch.tensor([ref[k]], dtype=torch.long))
    for k in ("timesteps", "sigmas"):
        verify_exact(k, data[k], torch.tensor(INPUTS[k], dtype=torch.float32))
    for k, length in (("text_positions", tokens), ("image_positions", shape[1])):
        expected[k] = ((length, 4), torch.float32)
        if (not tiny or k == "text_positions") and hashlib.sha256(tensor_bytes(data[k])).hexdigest() != ref[k + "_sha256"]:
            raise ValueError(f"Unexpected {k}")
    noise = data["initial_noise"].bfloat16()
    if not tiny and hashlib.sha256(tensor_bytes(noise)).hexdigest() != ref["initial_noise_sha256"]:
        raise ValueError("Initial noise mismatch")
    times = torch.cat((data["timesteps"] / 1000, torch.zeros(1))).to(dtype)
    if dtype == torch.bfloat16:
        verify_exact("BF16 times", times, torch.tensor(INPUTS["model_times_bf16"], dtype=dtype))
    for i in STEPS:
        def at(key):
            return data[f"{key}_{i:02}"]
        for key in ("denoiser", "scheduler", "scheduler_input", "velocity"):
            expected[f"{key}_{i:02}"] = (shape, dtype)
        for key, target in (("hidden_states", at("scheduler_input")), ("encoder_hidden_states", data["text_encoder"]),
                            ("txt_ids", data["text_positions"]), ("img_ids", data["image_positions"])):
            verify_exact(key, at("denoiser_input_" + key), target)
        verify_exact("current", at("model_time"), times[i:i+1])
        verify_exact("target", at("target_time"), times[i+1:i+2])
        verify_exact("time", at("scheduler_time"), data["timesteps"][i:i+1])
        verify_exact("velocity", at("velocity"), at("denoiser"))
    verify_exact("first sample", data["scheduler_input_00"], data["initial_noise"])
    for k, (dims, kind) in expected.items():
        if data[k].shape != dims or data[k].dtype != kind:
            raise ValueError(f"{k}: {data[k].shape}, {data[k].dtype}, expected {dims}, {kind}")
    if any(not x.isfinite().all() for x in data.values()):
        raise ValueError("Nonfinite observation")
    rgb = data["final_image"]
    if rgb.min() < 0 or rgb.max() > 1 or rgb.min() == rgb.max():
        raise ValueError("Invalid image")


def summarize(root, tiny=False):
    environments = {run: read_json(root / run / "environment.json") for run in RUNS}
    base = environments["bf16"]
    for run, env in environments.items():
        if (env != dict(base, parameter_dtypes=profile(run)) or env["revision"] != ASSETS["revision"]
                or env["model_id"] != ASSETS["model"] or not env["deterministic_algorithms"]
                or env["assets_sha256"] != digest(ROOT / "docs/specs/flux3-image-klein-assets.json")
                or env["device"] != ("cpu" if tiny else "mps") or env["oracle_sha256"] != digest(Path(__file__))):
            raise ValueError(f"Inconsistent environment for {run}")
    checks = teacher_forced()
    manifest = dict(environment=base, teacher_forced=checks, reference_profile=profile("bf16"), cases={})
    results, proposal = {}, {}
    for name, case in cases(tiny).items():
        obs, runs = {}, {}
        for run in RUNS:
            t, receipt = load_case(root / run, name)
            validate(name, case, run, t, tiny)
            if (receipt["inputs"] != case or receipt["steps"] != 16 or receipt["guidance_active"]
                    or receipt["guidance_scale"] is not None
                    or receipt["image_sha256"] != digest(root / run / name / "image.png")):
                raise ValueError(f"Invalid receipt for {run}/{name}")
            expected = {key: ("cpu" if tiny or key == "final_image" else "mps") for key in t}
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
            elif not key.startswith(("velocity_", "scheduler_input_", "denoiser_input_")):
                verify_exact(key, value, b[key])
            stages[key] = entry
        for check in checks.values():
            for member in [*check["inputs"].values(), check["expected"]]:
                if member not in stages:
                    raise ValueError(f"Missing observation {member}")
        manifest["cases"][name] = dict(inputs=case, stages=stages, steps=16, guidance_active=False,
            guidance_scale=None, reference_tensor_file=f"{MODEL}/bf16/{name}/tensors.safetensors",
            reference_tensor_file_sha256=runs["bf16"]["tensor_file_sha256"])
        results[name] = dict(metrics=distances, runs=runs)
        proposal[name] = limits
    write_json(root / "fixtures.json", manifest)
    write_json(root / "measurements.json", dict(environments=environments, cases=results))
    write_json(root / "proposal.json", dict(status="proposed", model=MODEL, multiplier=MARGIN,
               channel_norm_floor=NORM_FLOOR, trajectory=proposal, teacher_forced="pending"))
    write_json(root / "manifest.json", {p.relative_to(root).as_posix(): dict(bytes=p.stat().st_size, sha256=digest(p))
               for p in sorted(root.rglob("*")) if p.is_file() and p.name != "manifest.json"})


def configure_mps():
    if not torch.backends.mps.is_available():
        raise RuntimeError("Reference MPS device required")
    torch.mps.set_per_process_memory_fraction(37 * GIB / torch.mps.recommended_max_memory())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "self-test", *RUNS, "summarize"))
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/n1")
    parser.add_argument("--fp32-case", choices=cases(False), help=argparse.SUPPRESS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = args.out / MODEL
    if args.fp32_case is not None:
        tiny = args.action == "self-test"
        if args.action not in ("self-test", "fp32") or args.fp32_case not in cases(tiny):
            parser.error("Unexpected FP32 worker request")
        if not tiny:
            configure_mps()
        if environment("fp32", tiny) != read_json(root / "fp32/environment.json"):
            raise ValueError("FP32 worker environment differs from its parent")
        run_case(root, "fp32", args.fp32_case, tiny)
        return
    if args.action == "verify":
        verify_assets()
        verify_inputs()
    elif args.action == "self-test":
        directory = Path(tempfile.mkdtemp(prefix="n1-test-", dir=ROOT / "build")) / MODEL
        torch.random.default_generator.manual_seed(29)
        for component in COMPONENTS:
            model = miniature(component)
            if component != "vae":
                model.bfloat16()
            model.save_pretrained(directory / "miniature" / component)
            del model
        for run in RUNS:
            run_suite(directory, run, tiny=True)
        summarize(directory, tiny=True)
        for case in read_json(directory / "measurements.json")["cases"].values():
            for stage in case["metrics"].values():
                if any(stage["repeat"].values()):
                    raise ValueError("Miniature repeat changed")
    elif args.action == "summarize":
        summarize(root)
    else:
        configure_mps()
        verify_assets()
        verify_inputs()
        run_suite(root, args.action)
    print(f"{args.action} complete")


if __name__ == "__main__":
    main()
