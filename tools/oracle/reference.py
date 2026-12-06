"""Measure pinned Diffusers pipelines through their Python interfaces."""
import argparse
from contextlib import ExitStack
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import resource
import subprocess
import time
from unittest.mock import patch

from diffusers import Flux2KleinPipeline, ZImagePipeline
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors.torch import load_file, save_file
import torch

MODELS = {
    "flux2-klein-4b": (
        "black-forest-labs/FLUX.2-klein-4B", "e7b7dc27f91deacad38e78976d1f2b499d76a294",
        Flux2KleinPipeline, 4, 1.0,
    ),
    "z-image-turbo": (
        "Tongyi-MAI/Z-Image-Turbo", "f332072aa78be7aecdf3ee76d5c247082da564a6",
        ZImagePipeline, 9, 0.0,
    ),
}

CASES = {
    "pear": dict(prompt="A green pear on a white ceramic plate, side view, soft daylight.",
                 width=256, height=256, seed=42),
    "boat": dict(prompt="A red paper boat on still water, with a reflection and a gray sky.",
                 width=320, height=256, seed=8675309),
    "pitcher": dict(prompt="A blue ceramic pitcher beside three lemons on a wooden table, with a sunlit window behind.",
                    width=1024, height=1024, seed=20261206),
}

STACK = ("diffusers", "transformers", "torch", "accelerate", "huggingface-hub",
         "tokenizers", "safetensors", "numpy", "pillow")
OBSERVED_STEPS = {"flux2-klein-4b": (0, 2, 3), "z-image-turbo": (0, 4, 7, 8)}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def tensor_bytes(tensor):
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


def dtype_name(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def capture(tensors, name, tensor):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name}: expected Tensor, got {type(tensor)}")
    if name in tensors:
        raise ValueError(f"{name}: duplicate observation")
    tensors[name] = tensor.detach().to(device="cpu", copy=True).contiguous()


def observe_call(stack, component, name, observer):
    original = getattr(component, name)

    @wraps(original)
    def observed(*args, **kwargs):
        result = original(*args, **kwargs)
        observer(args, kwargs, result)
        return result

    stack.enter_context(patch.object(component, name, observed))


def memory():
    torch.mps.synchronize()
    return {
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "mps_allocated_bytes": torch.mps.current_allocated_memory(),
        "mps_driver_allocated_bytes": torch.mps.driver_allocated_memory(),
    }


def run_case(pipe, case, directory, steps, guidance, chosen, witness_noise):
    tensors = {}
    devices = {}
    memory_samples = {"start": memory()}
    step = 0

    def record(name, value):
        capture(tensors, name, value)
        devices[name] = value.device.type

    def text_encoder(_module, args, kwargs, _result):
        record("token_ids", kwargs["input_ids"] if "input_ids" in kwargs else args[0])
        record("attention_mask", kwargs["attention_mask"])

    def conditioning(_args, _kwargs, result):
        first = result[0]
        if isinstance(first, torch.Tensor):
            record("text_encoder", first)
            record("text_positions", result[1])
        else:
            assert len(first) == 1
            record("text_encoder", first[0])
        memory_samples["text"] = memory()

    def latent_preparation(_args, _kwargs, result):
        record("initial_noise", result[0] if isinstance(result, tuple) else result)
        if isinstance(result, tuple):
            record("image_positions", result[1])

    def denoiser_input(_module, args, kwargs):
        if step not in chosen:
            return
        suffix = f"{step:02d}"
        if "hidden_states" in kwargs:
            for name in ("hidden_states", "encoder_hidden_states", "txt_ids", "img_ids"):
                record(f"denoiser_input_{name}_{suffix}", kwargs[name])
            record(f"model_time_{suffix}", kwargs["timestep"])
        else:
            latents, timestep, conditioning = args[:3]
            assert len(latents) == len(conditioning) == 1
            record(f"denoiser_input_hidden_states_{suffix}", latents[0])
            record(f"denoiser_input_encoder_hidden_states_{suffix}", conditioning[0])
            record(f"model_time_{suffix}", timestep)

    def denoise(_module, _args, _kwargs, result):
        output = result[0]
        if step in chosen:
            record(f"denoiser_{step:02d}", output if isinstance(output, torch.Tensor) else output[0])
            memory_samples[f"denoiser_{step:02d}"] = memory()

    def update(args, _kwargs, result):
        nonlocal step
        if step in chosen:
            record(f"velocity_{step:02d}", args[0])
            record(f"scheduler_time_{step:02d}", args[1].reshape(1))
            record(f"scheduler_input_{step:02d}", args[2])
            record(f"scheduler_{step:02d}", result[0])
        step += 1

    def decode(args, _kwargs, result):
        record("vae_input", args[0])
        record("vae_decode", result[0])
        memory_samples["vae"] = memory()

    with ExitStack() as stack:
        stack.callback(pipe.text_encoder.register_forward_hook(text_encoder, with_kwargs=True).remove)
        stack.callback(pipe.transformer.register_forward_pre_hook(denoiser_input, with_kwargs=True).remove)
        stack.callback(pipe.transformer.register_forward_hook(denoise, with_kwargs=True).remove)
        observe_call(stack, pipe, "encode_prompt", conditioning)
        observe_call(stack, pipe, "prepare_latents", latent_preparation)
        observe_call(stack, pipe.scheduler, "step", update)
        observe_call(stack, pipe.vae, "decode", decode)
        kwargs = {key: value for key, value in case.items() if key != "seed"}
        generator = torch.Generator(device="cpu").manual_seed(case["seed"])
        start = time.monotonic()
        result = pipe(
            **kwargs, num_inference_steps=steps, guidance_scale=guidance,
            generator=generator, latents=witness_noise, output_type="np",
        )
        torch.mps.synchronize()
        elapsed = time.monotonic() - start
    if step != steps:
        raise ValueError(f"Recorded {step} updates, expected {steps}")
    record("timesteps", pipe.scheduler.timesteps)
    record("sigmas", pipe.scheduler.sigmas)
    record("final_image", torch.from_numpy(result.images))
    for name in ("text_encoder", "initial_noise", "vae_decode", f"denoiser_{chosen[0]:02d}"):
        if devices[name] != "mps":
            raise RuntimeError(f"{name} unexpectedly ran on {devices[name]}")
    directory.mkdir(parents=True, exist_ok=True)
    save_file(tensors, directory / "tensors.safetensors")
    Image.fromarray((result.images[0].clip(0, 1) * 255).round().astype("uint8")).save(directory / "image.png")
    write_json(directory / "run.json", {
        "inputs": case, "steps": steps, "guidance_scale": guidance,
        "guidance_active": pipe.do_classifier_free_guidance,
        "observed_devices": devices,
        "wall_seconds": elapsed, "memory_samples": memory_samples,
        "mps_recommended_max_bytes": torch.mps.recommended_max_memory(),
        "tensor_file_sha256": sha256((directory / "tensors.safetensors").read_bytes()).hexdigest(),
    })
    print(f"{directory}: {elapsed:.2f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("run", choices=("bf16", "repeat", "fp32"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/g3a"))
    parser.add_argument("--case", choices=CASES, action="append", help="Run selected cases in suite order.")
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("The reference run requires a functioning MPS device.")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    repo, revision, pipeline, steps, guidance = MODELS[args.model]
    snapshot = snapshot_download(repo, revision=revision, local_files_only=True, token=False)
    dtype = torch.float32 if args.run == "fp32" else torch.bfloat16
    directory = args.out / args.model / args.run
    print(f"Loading {repo}@{revision} ({args.run})", flush=True)
    pipe = pipeline.from_pretrained(snapshot, torch_dtype=dtype, local_files_only=True,
                                    use_safetensors=True).to("mps")
    print(f"Loaded {repo}: {memory()}", flush=True)
    pipe.set_progress_bar_config(disable=True)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "environment.json", {
        "model_id": repo, "revision": revision, "device": "mps",
        "python": platform.python_version(), "arch": platform.machine(),
        "macos_version": platform.mac_ver()[0],
        "macos_build": subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip(),
        "packages": {name: version(name) for name in STACK},
        "torch_revision": torch.version.git_version,
        "parameter_dtypes": {
            name: sorted({dtype_name(p) for p in getattr(pipe, name).parameters()})
            for name in ("text_encoder", "transformer", "vae")
        },
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    })
    for name, case in CASES.items():
        if args.case and name not in args.case:
            continue
        noise = None
        if args.run == "fp32":
            baseline = args.out / args.model / "bf16" / name / "tensors.safetensors"
            noise = load_file(baseline)["initial_noise"].to(dtype=torch.float32)
            if args.model == "flux2-klein-4b":
                # The public input takes a grid, while the observation stores a token sequence.
                noise = noise.transpose(1, 2).reshape(
                    1, noise.shape[-1], case["height"] // 16, case["width"] // 16
                ).contiguous()
        run_case(pipe, case, directory / name, steps, guidance, OBSERVED_STEPS[args.model], noise)


if __name__ == "__main__":
    main()
