"""Replay a recorded native Turbo denoiser step with the pinned reference."""
import argparse
from contextlib import ExitStack
from itertools import combinations
import json
from pathlib import Path
import tempfile
import threading
import time

import qwen_image_21 as oracle
from qwen_turbo_sensitivity import REFERENCE, REFERENCE_SHA, max_ulp_distance, perturb
from safetensors.torch import load_file, save_file
import torch

OUTPUT = oracle.ROOT / "artifacts/t2-step"
VARIANTS = ("bf16", "seed-1", "seed-2", "seed-3", "fp32")
COUNTS = (1, 10, 100, 1000)
NATIVE_SHAPE = (1, 16384, 64)


def input_keys(step):
    return oracle.teacher_forced()[f"denoiser_{step:02}"]["inputs"]


def read_primary(step, check_environment=False):
    manifest_path = REFERENCE / "manifest.json"
    if oracle.digest(manifest_path) != REFERENCE_SHA:
        raise ValueError("Unexpected T2 reference manifest")
    manifest = oracle.read_json(manifest_path)
    for name in ("bf16/environment.json", "bf16/native/trajectory.safetensors"):
        row = manifest[name]
        path = REFERENCE / name
        if row["bytes"] != path.stat().st_size or row["sha256"] != oracle.digest(path):
            raise ValueError(f"T2 evidence changed: {name}")
    if check_environment and oracle.environment("bf16", False) != oracle.read_json(REFERENCE / "bf16/environment.json"):
        raise ValueError("Different capture environment from the T2 primary")
    keys = {*input_keys(0).values(), *input_keys(step).values(), f"velocity_{step:02}"}
    with oracle.safe_open(REFERENCE / "bf16/native/trajectory.safetensors", framework="pt", device="cpu") as src:
        data = {key: src.get_tensor(key) for key in keys}
    validate_velocity(data[f"velocity_{step:02}"], NATIVE_SHAPE, torch.bfloat16)
    if data["image_shape"].tolist() != [[1, 128, 128]]:
        raise ValueError("Unexpected native image grid")
    return data


def prepare(data, index, dtype, device, seed):
    fields = {name: data[key] for name, key in input_keys(index).items()}
    _, h, w = fields["img_shapes"][0].tolist()
    t = fields["encoder_hidden_states"].shape[1]
    oracle.verify_exact("joint rotary positions", fields["positions"], oracle.positions(t, h, w))
    x = fields["hidden_states"]
    moved = perturb(x, seed)
    if max_ulp_distance(x, moved) != int(bool(seed)):
        raise ValueError("Unexpected latent ULP distance")
    hidden = moved.to(device=device, dtype=dtype)
    if index == 0:
        # The pipeline's initial packed draw has the channel-first storage layout.
        hidden = hidden.transpose(1, 2).contiguous().transpose(1, 2)
    return dict(hidden_states=hidden, timestep=fields["model_time"].to(device=device, dtype=dtype),
                encoder_hidden_states=fields["encoder_hidden_states"].to(device=device, dtype=dtype),
                encoder_hidden_states_mask=None, img_shapes=[[tuple(fields["img_shapes"][0].tolist())]],
                img_mask=fields["img_mask"].to(device), attention_kwargs=None, return_dict=False)


@torch.no_grad()
def replay(data, folder, step, variant, tiny):
    device = "cpu" if tiny else "mps"
    dtype = torch.float32 if variant == "fp32" else torch.bfloat16
    seed = int(variant[-1]) if variant.startswith("seed-") else 0
    net = oracle.stage(folder / "transformer", device, dtype, False)
    samples = {}
    oracle.sample(samples, "loaded", device)
    cache = oracle.dit.QwenImage21KVCache(len(net.transformer_blocks))

    def predict(index, mode, shift_seed):
        args = prepare(data, index, dtype, device, shift_seed)
        with net.cache_context("cond"):
            result = net(**args, kv_cache=cache, kv_cache_mode=mode)[0]
        oracle.sample(samples, mode, device)
        return result[:, -args["hidden_states"].shape[1]:]

    with ExitStack() as stack:
        oracle.cpu_rotations(stack, net)
        stack.enter_context(oracle.sliced_attention(4 if tiny else 256))
        if step:
            predict(0, "extract", 0)
        velocity = predict(step, "cached" if step else "extract", seed).cpu().contiguous()
    expected = data[f"velocity_{step:02}"]
    validate_velocity(velocity, expected.shape, dtype)
    if variant == "bf16":
        try:
            oracle.verify_exact("isolated BF16 velocity", velocity, expected)
        except ValueError as exc:
            raise ValueError(f"{exc}: {oracle.metrics(velocity, expected, -1)}") from exc
    return velocity, samples


def validate_velocity(velocity, shape, dtype):
    if velocity.shape != shape or velocity.dtype != dtype or not velocity.isfinite().all():
        raise ValueError(f"Expected finite velocity {tuple(shape)} in {dtype}")


def run_variant(step, variant):
    dest = OUTPUT / f"step-{step:02}" / variant
    if dest.exists():
        raise FileExistsError(f"Replay already exists: {dest}")
    if not torch.backends.mps.is_available():
        raise RuntimeError("Reference MPS device required")
    data = read_primary(step, check_environment=True)
    if variant != "bf16":
        oracle.verify_exact("replayed BF16 primary", read_replay(step, "bf16"), data[f"velocity_{step:02}"])
    oracle.verify_assets()
    threading.Thread(target=oracle.guard_worker, daemon=True).start()
    torch.mps.set_per_process_memory_fraction(32 * oracle.GIB / torch.mps.recommended_max_memory())
    started = time.monotonic()
    velocity, samples = replay(data, oracle.SNAPSHOT, step, variant, False)
    dest.mkdir(parents=True)
    path = dest / "velocity.safetensors"
    save_file({"velocity": velocity}, path)
    oracle.write_json(dest / "run.json", dict(step=step, variant=variant, reference_manifest_sha256=REFERENCE_SHA,
                      primary_velocity_sha256=oracle.checksum(data[f"velocity_{step:02}"]),
                      velocity_file_sha256=oracle.digest(path), script_sha256=oracle.digest(Path(__file__)),
                      recorded_input_dtype="bfloat16", prefix_prefill_step=0 if step else None,
                      environment=oracle.environment("fp32" if variant == "fp32" else "bf16", False),
                      wall_seconds=time.monotonic()-started, memory_samples=samples))
    print(f"Saved step {step}, {variant}")


def read_velocity(path, dtype):
    with oracle.safe_open(path, framework="pt", device="cpu") as src:
        if list(src.keys()) != ["velocity"]:
            raise ValueError("Expected exactly one tensor named velocity")
        velocity = src.get_tensor("velocity")
    validate_velocity(velocity, NATIVE_SHAPE, dtype)
    return velocity


def read_replay(step, variant):
    dest = OUTPUT / f"step-{step:02}" / variant
    path = dest / "velocity.safetensors"
    row = oracle.read_json(dest / "run.json")
    if (row["reference_manifest_sha256"] != REFERENCE_SHA or row["step"] != step or row["variant"] != variant
            or row["script_sha256"] != oracle.digest(Path(__file__)) or row["velocity_file_sha256"] != oracle.digest(path)):
        raise ValueError(f"Replay evidence mismatch: step {step}, {variant}")
    return read_velocity(path, torch.float32 if variant == "fp32" else torch.bfloat16)


def localize(observed, target, width):
    by_token = (observed.double() - target.double()).square().sum(dim=-1)[0]
    total = by_token.sum().item()
    ranked = torch.argsort(by_token, descending=True, stable=True)
    ranked = ranked[by_token[ranked] > 0][:max(COUNTS)]
    locations = [dict(index=i, row=i // width, column=i % width) for i in ranked.tolist()]
    reduced = {}
    for count in COUNTS:
        ids = ranked[:count]
        keep = torch.ones(by_token.shape, dtype=torch.bool)
        keep[ids] = False
        reduced[str(count)] = dict(removed_tokens=ids.numel(),
                                   squared_error_share=by_token[ids].sum().item() / total if total else 0.0,
                                   remaining_metrics=oracle.metrics(observed[:, keep], target[:, keep], -1))
    return dict(metrics=oracle.metrics(observed, target, -1), total_squared_error=total,
                largest_error_tokens=locations, excluding_top_tokens=reduced)


def compare(step, engine):
    primary = read_primary(step)[f"velocity_{step:02}"]
    velocities = {name: read_replay(step, name) for name in VARIANTS}
    oracle.verify_exact("replayed BF16 primary", velocities["bf16"], primary)
    report = dict(step=step, reference_manifest_sha256=REFERENCE_SHA, pairs=[])
    if engine is not None:
        before = oracle.digest(engine)
        velocities["engine"] = read_velocity(engine, torch.bfloat16)
        if oracle.digest(engine) != before:
            raise ValueError("External velocity changed")
        report["engine_file_sha256"] = before
    for target, observed in combinations(velocities, 2):
        report["pairs"].append(dict(observed=observed, target=target,
                                    **localize(velocities[observed], velocities[target], 128)))
    print(json.dumps(report, indent=2, allow_nan=False))


def self_test():
    with tempfile.TemporaryDirectory(prefix="t2-step-", dir=oracle.ROOT / "build") as directory:
        root = Path(directory)
        torch.random.default_generator.manual_seed(29)
        oracle.miniature(root / "miniature")
        (root / "bf16").mkdir()
        oracle.trajectory(root, "bf16", "boat", True)
        data = load_file(root / "bf16/boat/trajectory.safetensors")
        for step in (0, 1, 2):
            replay(data, root / "miniature", step, "bf16", True)
        perturbed, _ = replay(data, root / "miniature", 1, "seed-1", True)
        fp32, _ = replay(data, root / "miniature", 1, "fp32", True)
        validate_velocity(perturbed, (1, 8, 64), torch.bfloat16)
        validate_velocity(fp32, (1, 8, 64), torch.float32)
    target = torch.ones(1, 16384, 2)
    observed = target.clone()
    observed[0, 129, 0] += 3
    observed[0, 5, 1] += 1
    result = localize(observed, target, 128)
    if (result["largest_error_tokens"] != [dict(index=129, row=1, column=1), dict(index=5, row=0, column=5)]
            or result["excluding_top_tokens"]["1"]["squared_error_share"] != 0.9
            or any(result["excluding_top_tokens"]["10"]["remaining_metrics"].values())):
        raise ValueError("Incorrect token localization")
    print("Step replay self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("replay", "compare", "self-test"))
    parser.add_argument("--step", type=int, choices=range(8))
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--engine", type=Path)
    args = parser.parse_args()
    if args.action == "self-test":
        if any(value is not None for value in (args.step, args.variant, args.engine)):
            parser.error("Self-test takes no step, variant or Engine tensor")
    elif args.step is None:
        parser.error("Choose a zero-based step index")
    elif args.action == "replay" and (args.variant is None or args.engine is not None):
        parser.error("Replay takes one reference variant")
    elif args.action == "compare" and args.variant is not None:
        parser.error("Compare takes all variants for the selected step")
    oracle.select_turbo()
    torch.set_num_threads(1 if args.action == "self-test" else 8)
    torch.use_deterministic_algorithms(True)
    if args.action == "self-test":
        self_test()
    elif args.action == "replay":
        run_variant(args.step, args.variant)
    else:
        compare(args.step, args.engine)


if __name__ == "__main__":
    main()
