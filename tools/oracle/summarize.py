"""Verify repeat runs and derive a freeze candidate from saved reference observations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from safetensors.torch import load_file
import torch

from reference import CASES, MODELS, OBSERVED_STEPS, dtype_name, tensor_bytes, write_json

GROUPS = ("text_encoder", "denoiser", "scheduler", "vae_decode", "final_image")
EXACT = {"token_ids", "attention_mask", "initial_noise", "timesteps", "sigmas",
         "image_positions", "text_positions"}
METRICS = ("max_absolute", "rmse", "cosine_distance", "max_channel_relative_l2",
           "p99_channel_relative_l2")
MARGIN = 1.25
NORM_FLOOR = 1e-12
INLINE_NOISE_LIMIT = 128 * 1024


def teacher_forced(model):
    """Roles at each independent public-stage boundary."""
    flux = model == "flux2-klein-4b"
    checks = {
        "text_encoder": {"inputs": {"input_ids": "token_ids", "attention_mask": "attention_mask"},
                         "expected": "text_encoder"},
        "vae_decode": {"inputs": {"latent": "vae_input"}, "expected": "vae_decode"},
    }
    for step in OBSERVED_STEPS[model]:
        suffix = f"{step:02d}"
        names = ("hidden_states", "encoder_hidden_states", "txt_ids", "img_ids") if flux else (
            "hidden_states", "encoder_hidden_states"
        )
        inputs = {name: f"denoiser_input_{name}_{suffix}" for name in names}
        inputs["model_time"] = f"model_time_{suffix}"
        checks[f"denoiser_{suffix}"] = {"inputs": inputs, "expected": f"denoiser_{suffix}"}
        checks[f"scheduler_{suffix}"] = {
            "inputs": {"sample": f"scheduler_input_{suffix}", "velocity": f"velocity_{suffix}",
                       "time": f"scheduler_time_{suffix}", "sigmas": "sigmas",
                       "timesteps": "timesteps"},
            "step_index": step,
            "expected": f"scheduler_{suffix}",
        }
    return checks


def group_of(name):
    prefix, _, index = name.rpartition("_")
    return prefix if index.isnumeric() else name


def channel_axis(model, name):
    group = group_of(name)
    if group in ("text_encoder", "final_image"):
        return -1
    if group == "vae_decode":
        return 1
    if model == "flux2-klein-4b":
        return -1
    return 0 if group == "denoiser" else 1


def channels(tensor, axis):
    return tensor.double().movedim(axis, 0).flatten(1)


def metrics(baseline, target, axis):
    if baseline.shape != target.shape:
        raise ValueError(f"Witness layout mismatch: {baseline.shape} vs {target.shape}")
    if torch.equal(baseline, target):
        return dict.fromkeys(METRICS, 0.0)
    a = channels(baseline, axis)
    b = channels(target, axis)
    delta = a - b
    error = delta.norm(dim=1) / b.norm(dim=1).clamp(min=NORM_FLOOR)
    cosine = (a * b).sum() / (a.norm() * b.norm()).clamp(min=NORM_FLOOR)
    return dict(zip(METRICS, (
        delta.abs().max().item(), delta.square().mean().sqrt().item(),
        1 - cosine.clamp(-1, 1).item(), error.max().item(),
        torch.quantile(error, 0.99).item(),
    )))


def read_json(path):
    return json.loads(path.read_text())


def load_case(root, case):
    path = root / case / "tensors.safetensors"
    run = read_json(root / case / "run.json")
    if sha256(path.read_bytes()).hexdigest() != run["tensor_file_sha256"]:
        raise ValueError(f"Recorded checksum mismatch: {path}")
    return load_file(path), run


def fingerprint(tensor, axis):
    flat = tensor.flatten()
    indices = sorted({i * (flat.numel() - 1) // 15 for i in range(16)})
    return {
        "channel_axis": axis % tensor.ndim,
        "channel_l2": [float(f"{n:.9g}") for n in channels(tensor, axis).norm(dim=1)],
        "samples": [[i, flat[i].item()] for i in indices],
    }


def verify_exact(name, a, b):
    if a.dtype != b.dtype or a.shape != b.shape or tensor_bytes(a) != tensor_bytes(b):
        raise ValueError(f"Exact-stage mismatch in {name}")


def check_layout_and_image(model, name, case, stages, steps):
    h, w = case["height"], case["width"]
    expected_noise = (1, (h // 16) * (w // 16), 128) if model == "flux2-klein-4b" else (
        1, 16, 2 * (h // 16), 2 * (w // 16)
    )
    shapes = {"initial_noise": expected_noise, "token_ids": (1, 512),
              "attention_mask": (1, 512), "timesteps": (steps,), "sigmas": (steps + 1,),
              "vae_decode": (1, 3, h, w), "final_image": (1, h, w, 3)}
    for key, shape in shapes.items():
        if stages[key].shape != shape:
            raise ValueError(f"{model}/{name}/{key}: wanted {shape}, got {stages[key].shape}")
    for step in OBSERVED_STEPS[model]:
        for prefix in ("denoiser", "scheduler", "scheduler_input", "velocity", "model_time"):
            if f"{prefix}_{step:02d}" not in stages:
                raise ValueError(f"{model}/{name}: missing {prefix} for step {step}")
    if model == "z-image-turbo":
        if stages["sigmas"][-2:].count_nonzero():
            raise ValueError(f"{model}/{name}: terminal Euler step must have zero sigma delta")
        verify_exact(f"{model}/{name}/terminal scheduler identity",
                     stages["scheduler_input_08"], stages["scheduler_08"])
    image = stages["final_image"]
    if image.min() < 0 or image.max() > 1 or image.min() == image.max():
        raise ValueError(f"{model}/{name}: invalid normalized RGB")


def summarize_model(model, artifacts, output):
    root = artifacts / model
    environments = {run: read_json(root / run / "environment.json")
                    for run in ("bf16", "repeat", "fp32")}
    if environments["bf16"] != environments["repeat"]:
        raise ValueError(f"Repeat environment mismatch for {model}")
    witness_identity = {key: value for key, value in environments["fp32"].items()
                        if key != "parameter_dtypes"}
    baseline_identity = {key: value for key, value in environments["bf16"].items()
                         if key != "parameter_dtypes"}
    if witness_identity != baseline_identity:
        raise ValueError(f"Witness environment mismatch for {model}")
    for run, environment in environments.items():
        expected = "float32" if run == "fp32" else "bfloat16"
        if any(dtypes != [expected] for dtypes in environment["parameter_dtypes"].values()):
            raise ValueError(f"Unexpected parameter dtypes for {model}/{run}")

    stages_with_bounds = ["text_encoder"]
    for group in ("denoiser", "scheduler"):
        stages_with_bounds.extend(f"{group}_{step:02d}" for step in OBSERVED_STEPS[model])
    stages_with_bounds.extend(("vae_decode", "final_image"))
    bounds = {}
    fixtures = {}
    observations = {}
    for case_name, case in CASES.items():
        bf16, run = load_case(root / "bf16", case_name)
        repeat, run_repeat = load_case(root / "repeat", case_name)
        fp32, run_witness = load_case(root / "fp32", case_name)
        runs = (run, run_repeat, run_witness)
        if any(row["inputs"] != case or row["steps"] != MODELS[model][3] or
               row["guidance_scale"] != MODELS[model][4] or row["guidance_active"] for row in runs):
            raise ValueError(f"Unexpected invocation in {model}/{case_name}")
        if bf16.keys() != repeat.keys() or bf16.keys() != fp32.keys():
            raise ValueError(f"Observation set mismatch in {model}/{case_name}")
        if not {"token_ids", "attention_mask", "initial_noise", "timesteps", "sigmas"} <= bf16.keys():
            raise ValueError(f"Missing exact stages in {model}/{case_name}")
        for stages in (bf16, repeat, fp32):
            check_layout_and_image(model, case_name, case, stages, run["steps"])

        stages = {}
        comparison = {}
        for name, tensor in sorted(bf16.items()):
            if any(not t.isfinite().all() for t in (tensor, repeat[name], fp32[name])):
                raise ValueError(f"Nonfinite {model}/{case_name}/{name}")
            raw = tensor_bytes(tensor)
            entry = {"shape": list(tensor.shape), "dtype": dtype_name(tensor),
                     "sha256": sha256(raw).hexdigest(),
                     "witness_dtype": dtype_name(fp32[name])}
            group = group_of(name)
            if name in EXACT or group in ("model_time", "scheduler_time"):
                verify_exact(f"{model}/{case_name}/{name}", tensor, repeat[name])
                if name == "initial_noise":
                    verify_exact(f"{case_name}/shared noise", tensor.float(), fp32[name].float())
                    if len(raw) <= INLINE_NOISE_LIMIT:
                        entry["file"] = f"{model}-{case_name}-noise.bin"
                        (output / entry["file"]).write_bytes(raw)
                else:
                    if name in EXACT:
                        verify_exact(f"{case_name}/matched witness inputs/{name}", tensor, fp32[name])
                    entry["values"] = tensor.tolist()
            elif group in GROUPS:
                if tensor.dtype != repeat[name].dtype:
                    raise ValueError(f"BF16 repeat dtype mismatch in {model}/{case_name}/{name}")
                axis = channel_axis(model, name)
                entry.update(fingerprint(tensor, axis))
                repeat_error = metrics(repeat[name], tensor, axis)
                witness_error = metrics(tensor, fp32[name], axis)
                comparison[name] = {"witness": witness_error, "repeat": repeat_error}
            stages[name] = entry
        for group in GROUPS:
            if not any(group_of(name) == group for name in comparison):
                raise ValueError(f"Missing required stage {group} in {model}/{case_name}")
        checks = teacher_forced(model)
        for check in checks.values():
            for name in (*check["inputs"].values(), check["expected"]):
                if name not in stages:
                    raise ValueError(f"{model}/{case_name}: missing teacher-forced tensor {name}")
        fixtures[case_name] = {
            "inputs": case, "steps": run["steps"], "guidance_scale": run["guidance_scale"],
            "guidance_active": run["guidance_active"], "stages": stages,
            "reference_tensor_file": f"{model}/bf16/{case_name}/tensors.safetensors",
            "reference_tensor_file_sha256": run["tensor_file_sha256"],
        }
        observations[case_name] = {"metrics": comparison,
                                   "runs": dict(zip(("bf16", "repeat", "fp32"), runs))}
        bounds[case_name] = {stage: comparison[stage]["witness"] for stage in stages_with_bounds}
    profile = {component: dtypes[0]
               for component, dtypes in environments["bf16"]["parameter_dtypes"].items()}
    write_json(output / f"{model}.json", {"environment": environments["bf16"],
                                         "cases": fixtures, "revision_format": 3,
                                         "reference_profile": profile,
                                         "teacher_forced": teacher_forced(model)})
    write_json(root / "measurements.json", {"cases": observations, "environments": environments})
    return profile, bounds


def write_tolerances(path, models, g3_terminal):
    lines = [
        '# G3a freeze candidate. See G3-reference.md for scope, gates and metric definitions.',
        'schema_version = 3',
        'status = "proposed"',
        'decision = "needs-user"',
        f'witness_multiplier = {MARGIN}',
        f'channel_norm_floor = {NORM_FLOOR}',
    ]
    for model, (profile, cases) in models.items():
        lines.extend(("", f'[reference_profiles.{model}]'))
        for component, dtype in sorted(profile.items()):
            lines.append(f'{component} = "{dtype}"')
        for case, stages in cases.items():
            for stage, distances in stages.items():
                lines.extend(("", f'[{model}.{case}.{stage}]'))
                if (model, stage) == ("z-image-turbo", "denoiser_08"):
                    lines.extend(('gating = false',
                                  'reason = "The final Euler update has zero sigma delta."'))
                for metric in METRICS:
                    lines.append(f'{metric} = {distances[metric] * MARGIN!r}')
    lines.extend(("", '[diagnostics.z-image-turbo.denoiser_08.g3_two_case]', 'gating = false'))
    for metric in METRICS:
        lines.append(f'{metric} = {g3_terminal[metric] * MARGIN!r}')
    for model in models:
        for stage in teacher_forced(model):
            lines.extend(("", f'[teacher_forced.{model}.{stage}]', 'status = "pending-g5"'))
            if (model, stage) == ("z-image-turbo", "denoiser_08"):
                lines.append('gating = false')
    path.write_text("\n".join(lines) + "\n")


def write_artifact_manifest(root):
    paths = []
    for model in MODELS:
        paths.append(root / model / "measurements.json")
        for run in ("bf16", "repeat", "fp32"):
            folder = root / model / run
            paths.append(folder / "environment.json")
            for case in CASES:
                paths.extend(folder / case / file for file in ("run.json", "tensors.safetensors", "image.png"))
    write_json(root / "manifest.json", {
        "format": 1,
        "files": {path.relative_to(root).as_posix(): {
            "bytes": path.stat().st_size, "sha256": sha256(path.read_bytes()).hexdigest(),
        } for path in paths},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/g3a"))
    parser.add_argument("--fixtures", type=Path, default=Path("tests/fixtures/reference"))
    parser.add_argument("--tolerances", type=Path,
                        default=Path("docs/validation/tolerances-proposed.toml"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.fixtures.mkdir(parents=True, exist_ok=True)
    bounds = {model: summarize_model(model, args.artifacts, args.fixtures) for model in MODELS}
    z_cases = read_json(args.artifacts / "z-image-turbo" / "measurements.json")["cases"]
    g3_terminal = {
        metric: max(z_cases[case]["metrics"]["denoiser_08"]["witness"][metric]
                    for case in ("pear", "boat"))
        for metric in METRICS
    }
    write_tolerances(args.tolerances, bounds, g3_terminal)
    write_artifact_manifest(args.artifacts)
    print("Both models: exact observations verified, metrics and fixture files written.")


if __name__ == "__main__":
    main()
