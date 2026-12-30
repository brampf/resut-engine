"""One-ULP initial-noise diagnostic for the pinned T2 reference."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from unittest.mock import patch

import qwen_image_21 as oracle
import torch

REFERENCE = oracle.ROOT / "artifacts/t2-run-1" / oracle.TURBO
OUTPUT = oracle.ROOT / "artifacts/t2-sensitivity"
REFERENCE_SHA = "92bffa2e6117df9a6538494624a3fe600516a96237c26f9f6ff96bfd057b9730"
CASES = ("pear", "repairs")


def perturb(noise, seed):
    if noise.device.type != "cpu" or noise.dtype != torch.bfloat16 or not noise.isfinite().all():
        raise ValueError("Expected finite CPU BF16 noise")
    if seed == 0:
        return noise
    direction = torch.randint(-1, 2, noise.shape, generator=torch.Generator().manual_seed(seed))
    target = torch.where(direction < 0, -torch.inf, torch.inf).to(noise.dtype)
    result = torch.where(direction == 0, noise, torch.nextafter(noise, target))
    if not result.isfinite().all():
        raise ValueError("Perturbation overflowed BF16")
    return result


def max_ulp_distance(a, b):
    def rank(x):
        bits = x.view(torch.int16).to(torch.int32)
        return torch.where(bits < 0, -(bits & 0x7fff), bits)

    return int((rank(a) - rank(b)).abs().max())


@contextmanager
def inject_noise(original, variant, seed):
    prepare_latents = oracle.Pipeline.prepare_latents

    def prepare(pipe, *args, **kwargs):
        latents, image_latents = prepare_latents(pipe, *args, **kwargs)
        oracle.verify_exact("original initial noise", latents.cpu(), original)
        if seed:
            # Preserve the oracle's tensor layout and its original draw.
            latents.copy_(variant)
        return latents, image_latents

    with patch.object(oracle.Pipeline, "prepare_latents", prepare):
        yield


def capture(root, case, seed, part, tiny):
    original = oracle.noise(oracle.cases(tiny)[case])
    variant = perturb(original, seed)
    if part == "trajectory":
        with inject_noise(original, variant, seed):
            oracle.trajectory(root, "bf16", case, tiny)
    else:
        # Keep all of the original decoder checks, with the expected draw replaced.
        with patch.object(oracle, "noise", return_value=variant):
            oracle.decode(root, "bf16", case, tiny)


def checked_reference(case):
    manifest_path = REFERENCE / "manifest.json"
    if oracle.digest(manifest_path) != REFERENCE_SHA:
        raise ValueError("Unexpected T2 reference manifest")
    manifest = oracle.read_json(manifest_path)
    paths = ["measurements.json", "proposal.json"]
    for run in ("bf16", "fp32"):
        paths.append(f"{run}/environment.json")
        paths.extend(f"{run}/{case}/{name}" for name in
                     ("trajectory.safetensors", "trajectory.json", "tensors.safetensors", "run.json", "image.png"))
    for name in paths:
        path = REFERENCE / name
        row = manifest[name]
        if path.stat().st_size != row["bytes"] or oracle.digest(path) != row["sha256"]:
            raise ValueError(f"T2 evidence changed: {name}")
    for run in ("bf16", "fp32"):
        if oracle.read_json(REFERENCE / run / "environment.json") != oracle.environment(run, False):
            raise ValueError(f"Different capture environment for {run}")
    observations, _ = oracle.load_observations(REFERENCE, case, oracle.REQUESTS[case], ("bf16", "fp32"), False)
    measurement = oracle.read_json(REFERENCE / "measurements.json")["cases"][case]["metrics"]
    proposal = oracle.read_json(REFERENCE / "proposal.json")["trajectory"][case]
    return observations, measurement, proposal


def measure(variant, observations, measurement, proposal):
    primary, witness = (observations[run] for run in ("bf16", "fp32"))
    noise = oracle.metrics(variant["initial_noise"], primary["initial_noise"], -1)
    stages = {}
    for stage in (*oracle.teacher_forced(), "final_image"):
        axis = 1 if stage == "vae_decode" else -1
        to_primary = oracle.metrics(variant[stage], primary[stage], axis)
        to_witness = oracle.metrics(variant[stage], witness[stage], axis)
        baseline = measurement[stage]["witness"]

        def ratios(values):
            return {key: value / baseline[key] if baseline[key] else None for key, value in values.items()}

        stages[stage] = dict(to_primary=to_primary, to_witness=to_witness, bf16_to_fp32=baseline,
                             primary_distance_ratio=ratios(to_primary), witness_distance_ratio=ratios(to_witness),
                             exceeded=[key for key, value in to_witness.items() if value > proposal[stage][key]])
    return dict(noise={key: noise[key] for key in ("cosine_distance", "rmse")}, stages=stages,
                exceedances=sum(len(stage["exceeded"]) for stage in stages.values()),
                values=sum(len(stage["to_witness"]) for stage in stages.values()))


def variant_dir(case, seed):
    return OUTPUT / case / f"seed-{seed}"


def run_variant(case, seed):
    dest = variant_dir(case, seed)
    observations, measurement, proposal = checked_reference(case)
    original = observations["bf16"]["initial_noise"]
    oracle.verify_exact("T2 seeded noise", oracle.noise(oracle.REQUESTS[case]), original)
    oracle.verify_assets()
    dest.mkdir(parents=True)
    (dest / "bf16").mkdir()
    oracle.write_json(dest / "environment.json", oracle.environment("bf16", False))
    for part in ("trajectory", "decode"):
        env = dict(os.environ, MallocLargeCache="0") if part == "decode" else os.environ
        subprocess.run(["/usr/bin/time", "-l", sys.executable, "-u", str(Path(__file__).resolve()),
                        "run", "--case", case, "--seed", str(seed), "--worker", part], env=env, check=True)
    data, receipt = oracle.load_case(dest / "bf16", case)
    oracle.verify_exact("captured perturbed noise", data["initial_noise"], perturb(original, seed))
    max_ulp = max_ulp_distance(data["initial_noise"], original)
    if max_ulp != int(seed != 0):
        raise ValueError(f"Unexpected maximum noise perturbation: {max_ulp} ULP")
    if oracle.digest(dest / "bf16" / case / "image.png") != receipt["image_sha256"]:
        raise ValueError("Variant image changed")
    result = measure(data, observations, measurement, proposal)
    result.update(case=case, perturbation_seed=seed, max_noise_ulp=max_ulp, reference_manifest_sha256=REFERENCE_SHA,
                  script_sha256=oracle.digest(Path(__file__)), image_sha256=receipt["image_sha256"],
                  tensor_file_sha256=receipt["tensor_file_sha256"],
                  original_noise_sha256=oracle.checksum(original),
                  perturbed_noise_sha256=oracle.checksum(data["initial_noise"]),
                  mps_euler_mismatches=oracle.mps_euler_mismatches(data))
    pending = dest / "result.json.tmp"
    oracle.write_json(pending, result)
    pending.rename(dest / "result.json")
    print(f"{case} seed {seed}: {result['exceedances']}/{result['values']} above proposal")


def summarize():
    print("| Case | Seed | Noise cosine distance | Noise RMSE | RGB cosine to BF16 | RGB cosine to FP32 | Above proposal |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for case in CASES:
        case_dir = OUTPUT / case
        variants = sorted(case_dir.glob("seed-*/result.json"), key=lambda p: int(p.parent.name[5:]))
        for path in variants:
            row = oracle.read_json(path)
            if (path.parent != variant_dir(case, row["perturbation_seed"]) or row["case"] != case
                    or row["reference_manifest_sha256"] != REFERENCE_SHA
                    or row["image_sha256"] != oracle.digest(path.parent / "bf16" / case / "image.png")):
                raise ValueError(f"Variant result does not match its evidence: {path.name}")
            noise = row["noise"]
            rgb = row["stages"]["final_image"]
            print(f"| {case} | {row['perturbation_seed']} | {noise['cosine_distance']:.6g} | "
                  f"{noise['rmse']:.6g} | {rgb['to_primary']['cosine_distance']:.6g} | "
                  f"{rgb['to_witness']['cosine_distance']:.6g} | {row['exceedances']}/{row['values']} |")


def self_test():
    # Test representable neighbors independently with known spacings on either side of ±1 and 0.
    sample = torch.tensor([1, -1, 0, -0.0], dtype=torch.bfloat16).repeat(256, 1)
    tiny = 2 ** -133
    lower = torch.tensor([1 - 2**-8, -1 - 2**-7, -tiny, -tiny], dtype=sample.dtype)
    upper = torch.tensor([1 + 2**-7, -1 + 2**-8, tiny, tiny], dtype=sample.dtype)
    for seed in range(1, 5):
        moved = perturb(sample, seed)
        oracle.verify_exact("deterministic perturbation", perturb(sample, seed), moved)
        if not ((moved == lower) | (moved == sample) | (moved == upper)).all():
            raise ValueError("Moved by more than one ULP")
        if not ((moved < sample).any() and (moved > sample).any() and (moved == sample).any()):
            raise ValueError("Missing a perturbation direction")
    with tempfile.TemporaryDirectory(prefix="t2-sensitivity-", dir=oracle.ROOT / "build") as directory:
        root = Path(directory)
        case = "boat"
        torch.random.default_generator.manual_seed(29)
        oracle.miniature(root / "miniature")
        for run in ("bf16", "fp32"):
            oracle.run_suite(root, run, True, case)
        control = root / "control"
        (control / "bf16").mkdir(parents=True)
        (control / "miniature").symlink_to(root / "miniature", target_is_directory=True)
        for part in ("trajectory", "decode"):
            capture(control, case, 0, part, True)
        for name in ("trajectory.safetensors", "tensors.safetensors", "image.png"):
            if oracle.digest(root / "bf16" / case / name) != oracle.digest(control / "bf16" / case / name):
                raise ValueError(f"Seed 0 differs: {name}")
        # Cover the nonzero injection and decoder validation path as well.
        perturbed = root / "variant"
        (perturbed / "bf16").mkdir(parents=True)
        (perturbed / "miniature").symlink_to(root / "miniature", target_is_directory=True)
        for part in ("trajectory", "decode"):
            capture(perturbed, case, 1, part, True)
        obs, _ = oracle.load_observations(root, case, oracle.cases(True)[case], ("bf16", "fp32"), True)
        data, _ = oracle.load_case(root / "variant/bf16", case)
        original = obs["bf16"]["initial_noise"]
        oracle.verify_exact("perturbed miniature capture", data["initial_noise"], perturb(original, 1))
        if max_ulp_distance(data["initial_noise"], original) != 1:
            raise ValueError("Miniature noise did not move by exactly one ULP at most")
        measurement = {key: dict(witness=value) for key, value in oracle.compare(root, case, True)["metrics"].items()}
        proposal = {key: {metric: value * oracle.MARGIN for metric, value in row["witness"].items()}
                    for key, row in measurement.items()}
        control_data, _ = oracle.load_case(control / "bf16", case)
        zero = measure(control_data, obs, measurement, proposal)
        nonzero = measure(data, obs, measurement, proposal)
        if zero["values"] != 95 or zero["exceedances"] or any(zero["noise"].values()):
            raise ValueError("Unexpected seed-zero measurements")
        if nonzero["values"] != 95 or not all(nonzero["noise"].values()):
            raise ValueError("Unexpected perturbed measurements")
    print("Sensitivity self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summarize", "self-test"))
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--seed", type=int, choices=range(5))
    parser.add_argument("--worker", choices=("trajectory", "decode"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.action == "run":
        if args.case is None or args.seed is None:
            parser.error("Choose one case and perturbation seed")
    elif args.case is not None or args.seed is not None or args.worker:
        parser.error("Case, seed and worker apply only to run")
    oracle.select_turbo()
    torch.set_num_threads(1 if args.action == "self-test" else 8)
    torch.use_deterministic_algorithms(True)
    if args.worker:
        dest = variant_dir(args.case, args.seed)
        if oracle.read_json(dest / "environment.json") != oracle.environment("bf16", False):
            raise ValueError("Environment changed")
        threading.Thread(target=oracle.guard_worker, daemon=True).start()
        if args.worker == "trajectory":
            if not torch.backends.mps.is_available():
                raise RuntimeError("Reference MPS device required")
            torch.mps.set_per_process_memory_fraction(32 * oracle.GIB / torch.mps.recommended_max_memory())
            oracle.check_language_attention("mps")
        elif os.environ.get("MallocLargeCache") != "0":
            raise ValueError("Decode requires MallocLargeCache=0")
        capture(dest, args.case, args.seed, args.worker, False)
    elif args.action == "run":
        run_variant(args.case, args.seed)
    elif args.action == "summarize":
        summarize()
    else:
        self_test()


if __name__ == "__main__":
    main()
