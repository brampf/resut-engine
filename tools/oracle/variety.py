"""Offline V1 reference recordings. Run from the repository root."""
import argparse
from contextlib import contextmanager
import gc
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import patch

# Import the offline oracles before any Hub or PyTorch imports.
import flux3 as f
import qwen_image_21 as q
import reference as g
import summarize as summary
import torch
from safetensors import safe_open
from transformers import AutoProcessor, AutoTokenizer

ROOT = f.ROOT
OUTPUT = ROOT / "artifacts/variety"
REFERENCE = ROOT / "tests/fixtures/reference"
FIXTURES = REFERENCE / "variety"
G3_MANIFEST = "7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba"
FLUX, Z = g.MODELS
MODELS = (FLUX, Z, f.MODEL, q.TURBO, q.BASE_MODEL)
PASSES = ("bf16", "fp32")
RESERVED = {"night", "market"}
# Diffusers 0.43 defaults to a nonzero last evaluation. G3a includes zero.
Z_SIGMAS = [1 - i / 8 for i in range(9)]
LONG = (
    "A square photograph of a potter's workshop on a sunny afternoon, seen from the open doorway. "
    "A long oak table stretches from the lower left corner toward the center of the room. "
    "At the near end, a round blue plate holds three ripe pears and a small knife with a white handle. "
    "A strip of green peel curls over the rim. Behind the plate stand two tall brown bottles, "
    "one filled with white daisies and the other with a single orange poppy. A pair of wire glasses "
    "rests on an open sketchbook to their right. The left page shows a pencil drawing of a jug. "
    "The right page is covered with small squares of red, yellow and blue paint. "
    "Across the far end of the table lie a wooden rolling pin, a damp gray cloth and six lumps of clay. "
    "On the floor below, a black dog with white paws sleeps in a shallow wicker basket. "
    "Against the wall on the left is a low brick shelf. Four pale green bowls sit upside down in a row "
    "on the top shelf, with a stack of white saucers below them. A yellow apron hangs from a nail beside "
    "a narrow mirror. In the center of the back wall, a large window looks out on a garden. "
    "The lower half of the window is open. A striped red curtain is tied back on the right. "
    "Outside, a stone path winds between purple flowers toward a white gate under an apple tree. "
    "Inside, just below the window, a young woman in a dark blue shirt sits on a low stool. "
    "Her sleeves are rolled up and both hands cup a wet clay vase on a spinning wheel. "
    "A metal bucket stands beside her left foot. Behind her, a row of finished pots dries on a high board. "
    "At the right edge of the picture, a broom leans against a tall green cupboard with brass handles. "
    "Sunlight falls across the woman's arms and draws a bright rectangle on the red tile floor. "
    "Fine dust floats in the light above the wheel."
)
CASES = {
    "sign": dict(width=768, height=512, seed=11, prompt=(
        'A hand-painted wooden shop sign above a green door that reads "FRESH BREAD" in large cream '
        'letters, with smaller words "open daily" below, morning light.')),
    "portrait": dict(width=512, height=768, seed=12, prompt=(
        "Portrait photograph of an older fisherman with a gray beard and a knitted cap, holding a "
        "coiled rope with both hands, overcast light, soft harbor background.")),
    "panorama": dict(width=1024, height=448, seed=13, prompt=(
        "Wide panorama of a mountain lake at sunrise, pine forest along the shore, thin fog above "
        "the water, snow on distant peaks.")),
    "long": dict(width=640, height=640, seed=14, prompt=LONG),
    "night": dict(width=512, height=512, seed=15, prompt=(
        "A narrow city street at night after rain, hundreds of small lights reflected in wet "
        "cobblestones, deep shadows, a single cyclist far away.")),
    "market": dict(width=768, height=512, seed=16, prompt=(
        "A crowded vegetable market seen from above, dozens of people between colorful stalls, "
        "baskets of tomatoes, lemons and eggplants, striped awnings.")),
}
PEAR = g.CASES["pear"]


def g3_snapshot(model):
    repo, rev = g.MODELS[model][:2]
    return Path(f.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "snapshots" / rev


def digest(tensor):
    return hashlib.sha256(g.tensor_bytes(tensor)).hexdigest()


def inputs(model, case):
    """Build validation inputs on CPU without loading a network or clipping a prompt."""
    prompt = case["prompt"]
    if model in g.MODELS:
        tokenizer = AutoTokenizer.from_pretrained(g3_snapshot(model) / "tokenizer", local_files_only=True)
        rendered = tokenizer.apply_chat_template([dict(role="user", content=prompt)], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=model == Z)
        ids = tokenizer.encode(rendered, add_special_tokens=False, truncation=False)
        fields = tokenizer(rendered, padding="max_length", max_length=512, truncation=False,
                           add_special_tokens=False, return_tensors="pt")
    elif model == f.MODEL:
        processor = AutoProcessor.from_pretrained(f.SNAPSHOT / "text_encoder", local_files_only=True)
        rendered = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        ids = processor.tokenizer.encode(rendered, add_special_tokens=False, truncation=False)
        context = SimpleNamespace(_execution_device=torch.device("cpu"), text_encoder=f.TokenProbe(),
                                  tokenizer=processor, vae_scale_factor=8, num_channels_latents=128)
        state = f.PipelineState(dict(prompt=prompt, width=case["width"], height=case["height"],
                                     batch_size=1, dtype=torch.bfloat16,
                                     generator=torch.Generator().manual_seed(case["seed"])))
        f.Flux3DistilledTextEncoderStep()(context, state)
        f.Flux3PrepareLatentsStep()(context, state)
        f.Flux3DistilledTextRoPEInputsStep()(context, state)
        fields = context.text_encoder.inputs
    else:
        pipe = q.pipeline()
        rendered = pipe.prompt_template_t2i.format(prompt)
        ids = pipe.processor.tokenizer.encode(rendered, add_special_tokens=False, truncation=False)
        fields = pipe.processor(text=[rendered], padding=True, padding_side="left", return_tensors="pt")
        if pipe._drop_idx != 14:
            raise ValueError("Qwen system prefix changed")
    tokens, mask = fields["input_ids"][0], fields["attention_mask"][0]
    if tokens[mask.bool()].tolist() != ids or len(ids) > 512 or (prompt == LONG and not 380 <= len(ids) <= 480):
        raise ValueError(f"{model}: unexpected prompt length or truncation ({len(ids)} tokens)")
    row = dict(inputs=case, token_ids=tokens.tolist(), attention_mask=mask.tolist(), token_count=len(ids))
    if model == f.MODEL:
        row.update(position_ids=fields["position_ids"][0].tolist(), text_positions_sha256=digest(state.txt_ids),
                   image_positions_sha256=digest(state.img_ids), initial_noise_sha256=digest(state.latents))
    elif model not in g.MODELS:
        row.update(position_ids=list(range(len(ids))), retained=len(ids)-14)
    return row


@contextmanager
def suite(model):
    """Scope the older oracles' case registries and Qwen variant to one model."""
    if model in g.MODELS:
        yield summary.teacher_forced(model)
    elif model == f.MODEL:
        yield f.teacher_forced()
    else:
        keys = ("MODEL", "ASSET_FILE", "FIXTURE", "ASSETS", "SNAPSHOT", "STEPS", "STEP_COUNT")
        with patch.multiple(q, REQUESTS=CASES, **{key: getattr(q, key) for key in keys}):
            if model == q.TURBO:
                q.select_turbo()
            yield q.teacher_forced()


def settings(model):
    if model in g.MODELS:
        steps, scale = g.MODELS[model][3:]
    elif model == f.MODEL:
        steps, scale = 16, None
    else:
        steps, scale = q.STEP_COUNT, 1.0
    return dict(steps=steps, guidance_scale=scale, guidance_active=False)


def assets(model):
    if model in g.MODELS:
        filename = "flux-assets.json" if model == FLUX else "z-image-assets.json"
        return ROOT / "swift/Sources/ResutEngine/Assets" / filename
    return ROOT / "docs/specs/flux3-image-klein-assets.json" if model == f.MODEL else q.ASSET_FILE


def environment(model, run):
    packages = {key: version(key) for key in (*g.STACK, "torchvision")}
    for package, expected in (("torch", "2.10.0"), ("diffusers", "0.43.0"), ("transformers", "5.27.1")):
        if packages[package] != expected:
            raise ValueError(f"Expected {package} {expected}")
    if model in g.MODELS:
        repo, revision = g.MODELS[model][:2]
        profile = dict.fromkeys(f.COMPONENTS, "float32" if run == "fp32" else "bfloat16")
        oracle = g
    else:
        oracle = f if model == f.MODEL else q
        repo, revision = oracle.ASSETS["model"], oracle.ASSETS["revision"]
        profile = oracle.profile(run)
    return dict(model_id=repo, revision=revision, assets_sha256=f.digest(assets(model)),
                parameter_dtypes=profile, packages=packages, torch_revision=torch.version.git_version,
                device="mps", python=platform.python_version(), macos_version=platform.mac_ver()[0],
                arch=platform.machine(), deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                tools={Path(p).name: f.digest(Path(p)) for p in
                       (__file__, g.__file__, summary.__file__, oracle.__file__)})


def capture_g3(root, model, run, name, case):
    snapshot = g3_snapshot(model)
    for asset in summary.read_json(assets(model))["assets"]:
        if f.digest(snapshot / asset["path"]) != asset["sha256"]:
            raise ValueError(f"Asset mismatch: {asset['path']}")
    _, _, pipeline, steps, scale = g.MODELS[model]
    dtype = torch.float32 if run == "fp32" else torch.bfloat16
    pipe = pipeline.from_pretrained(snapshot, torch_dtype=dtype, local_files_only=True,
                                    use_safetensors=True).to("mps")
    pipe.set_progress_bar_config(disable=True)
    for key in f.COMPONENTS:
        if {p.dtype for p in getattr(pipe, key).parameters()} != {dtype}:
            raise ValueError(f"Unexpected precision in {key}")
    noise = None
    if run == "fp32":
        with safe_open(root / "bf16" / name / "tensors.safetensors", framework="pt") as src:
            noise = src.get_tensor("initial_noise").float()
        if model == FLUX:
            noise = noise.transpose(1, 2).reshape(1, 128, case["height"]//16, case["width"]//16).contiguous()
    request = dict(case, sigmas=Z_SIGMAS.copy()) if model == Z else case
    g.run_case(pipe, request, root / run / name, steps, scale, g.OBSERVED_STEPS[model], noise)


def capture(root, model, run, name, row):
    if not torch.backends.mps.is_available():
        raise RuntimeError("Reference MPS device required")
    if model in g.MODELS:
        capture_g3(root, model, run, name, row["inputs"])
    elif model == f.MODEL:
        f.configure_mps()
        f.verify_assets()
        with patch.object(f, "INPUTS", dict(f.INPUTS, cases={name: row})):
            f.run_case(root, run, name, False)
    else:
        q.verify_assets()
        torch.set_num_threads(8)
        threading.Thread(target=q.guard_worker, daemon=True).start()
        torch.mps.set_per_process_memory_fraction(32 * q.GIB / torch.mps.recommended_max_memory())
        if run != "fp32":
            q.check_language_attention("mps")
        q.trajectory(root, run, name, False)
        gc.collect()
        torch.mps.synchronize()
        torch.mps.empty_cache()
        dest = root / run / name
        g.write_json(dest / "inputs.json", dict(cases={name: row}))
        with patch.object(q, "FIXTURE", dest / "inputs.json"):
            q.decode(root, run, name, False)


def validate_g3(model, run, name, row, tensors):
    case = row["inputs"]
    summary.check_layout_and_image(model, name, case, tensors, settings(model)["steps"])
    for key in ("token_ids", "attention_mask"):
        dtype = torch.bool if model == Z and key == "attention_mask" else torch.long
        summary.verify_exact(key, tensors[key], torch.tensor([row[key]], dtype=dtype))
    generator = torch.Generator().manual_seed(case["seed"])
    h, w = case["height"]//16, case["width"]//16
    if model == FLUX:
        noise = torch.randn((1, 128, h, w), generator=generator, dtype=torch.bfloat16)
        noise = noise.flatten(2).transpose(1, 2).contiguous()
    else:
        noise = torch.randn((1, 16, 2*h, 2*w), generator=generator, dtype=torch.float32)
    summary.verify_exact("noise", tensors["initial_noise"], noise.float() if run == "fp32" else noise)
    summary.verify_exact("first sample", tensors["scheduler_input_00"], tensors["initial_noise"])
    for step in g.OBSERVED_STEPS[model]:
        summary.verify_exact("scheduler time", tensors[f"scheduler_time_{step:02}"],
                             tensors["timesteps"][step:step+1])
    old = summary.read_json(REFERENCE / f"{model}.json")["cases"]["pear"]["stages"]
    for key, tensor in tensors.items():
        if g.dtype_name(tensor) != old[key]["witness_dtype" if run == "fp32" else "dtype"]:
            raise ValueError(f"Unexpected {key} dtype")
    if model == Z:
        for key in ("timesteps", "sigmas"):
            summary.verify_exact(key, tensors[key], torch.tensor(old[key]["values"]))


def load(root, model, run, name, row, checks):
    path = root / run / name
    data, receipt = summary.load_case(root / run, name)
    expected = dict(inputs=row["inputs"], reserved=name in RESERVED, environment=environment(model, run),
                    model=model, case=name, **settings(model))
    if model == Z:
        expected["base_sigmas"] = Z_SIGMAS
    if any(receipt[k] != v for k, v in expected.items()) or receipt["pass"] != run:
        raise ValueError(f"Recording settings changed for {model}/{run}/{name}")
    if receipt["image_sha256"] != f.digest(path / "image.png"):
        raise ValueError(f"Image changed for {model}/{run}/{name}")
    keys = {"initial_noise", "final_image", *checks}
    for check in checks.values():
        keys.update(check["inputs"].values())
    if model in (FLUX, f.MODEL):
        keys.update(("image_positions", "text_positions"))
    if data.keys() != keys:
        raise ValueError(f"Unexpected observation set: {keys ^ data.keys()}")
    cpu = {"final_image"}
    if model in (q.BASE_MODEL, q.TURBO):
        cpu.update(("joint_positions", "vae_input", "vae_decode"))
    if receipt["observed_devices"] != {k: "cpu" if k in cpu else "mps" for k in data}:
        raise ValueError(f"Unexpected devices for {model}/{run}/{name}")
    if model in g.MODELS:
        if any(not t.isfinite().all() for t in data.values()):
            raise ValueError("Nonfinite observation")
        if name != "pear":
            validate_g3(model, run, name, row, data)
    elif model == f.MODEL:
        with patch.object(f, "INPUTS", dict(f.INPUTS, cases={name: row})):
            f.validate(name, row["inputs"], run, data, False)
    else:
        if receipt["sha256"] != f.digest(path / "trajectory.safetensors"):
            raise ValueError("Trajectory changed")
        if summary.read_json(path / "inputs.json") != dict(cases={name: row}):
            raise ValueError("Qwen input record changed")
        with patch.object(q, "FIXTURE", path / "inputs.json"):
            q.validate(name, row["inputs"], run, data, False)
    return data, receipt


def record(root, model, run, name, checks):
    case = PEAR if name == "pear" else CASES[name]
    row = inputs(model, case)
    dest = root / run / name
    if dest.exists():
        load(root, model, run, name, row, checks)
        print(f"Verified, skipping {model}/{run}/{name}")
        return
    if run == "fp32":
        load(root, model, "bf16", name, row, checks)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # A kill can leave only an unreferenced hidden workspace. Publish with one rename.
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=dest.parent) as tmp:
        work = Path(tmp)
        (work / run).mkdir()
        if run == "fp32":
            (work / "bf16").symlink_to(root / "bf16", target_is_directory=True)
        stage = work / run / name
        env = environment(model, run)
        capture(work, model, run, name, row)
        receipt = summary.read_json(stage / "run.json")
        if model == Z:
            receipt["base_sigmas"] = receipt["inputs"].pop("sigmas")
        receipt.update(model=model, case=name, reserved=name in RESERVED, environment=env)
        receipt.setdefault("image_sha256", f.digest(stage / "image.png"))
        receipt["pass"] = run
        g.write_json(stage / "run.json", receipt)
        load(work, model, run, name, row, checks)
        stage.rename(dest)
    print(f"Recorded {model}/{run}/{name}", flush=True)


def rmse(a, b):
    if a.shape != b.shape:
        raise ValueError(f"Different shapes: {a.shape} and {b.shape}")
    return (a.double() - b.double()).square().mean().sqrt().item()


def axis(model, key, tensor):
    group = summary.group_of(key)
    if group in ("vae_input", "vae_decode"):
        return 1
    if model == Z:
        if group in ("denoiser", "denoiser_input_hidden_states"):
            return 0
        if group in ("scheduler", "scheduler_input", "velocity", "initial_noise"):
            return 1
    return tensor.ndim - 1


def describe(model, name, row, recordings):
    primary, witness = (recordings[k][0] for k in PASSES)
    summary.verify_exact("shared noise", primary["initial_noise"].float(), witness["initial_noise"])
    for key in (*summary.EXACT, "position_ids", "joint_positions", "image_shape", "slot_mask"):
        if key in primary and key != "initial_noise":
            summary.verify_exact(key, primary[key], witness[key])
    stages = {}
    for key, a in sorted(primary.items()):
        b = witness[key]
        entry = dict(shape=list(a.shape), dtype=g.dtype_name(a), witness_dtype=g.dtype_name(b),
                     channel_axis=axis(model, key, a), sha256=digest(a), witness_sha256=digest(b),
                     reference_rmse=rmse(a, b))
        if "repeat" in recordings:
            repeat = recordings["repeat"][0][key]
            summary.verify_exact(f"sign repeat {key}", a, repeat)
        stages[key] = entry
    result = dict(inputs=row["inputs"], token_count=row["token_count"], reserved=name in RESERVED,
                  stages=stages, **settings(model))
    if model not in g.MODELS:
        result.update(row)
    if "retained" in row:
        result.update(initial_noise_sha256=stages["initial_noise"]["sha256"],
                      joint_positions_sha256=stages["joint_positions"]["sha256"],
                      sigmas=primary["sigmas"].tolist(), timesteps=primary["timesteps"].tolist(),
                      model_times_bf16=(primary["timesteps"].bfloat16() / 1000).tolist())
    for run, (_, receipt) in recordings.items():
        prefix = {"bf16": "reference", "fp32": "witness", "repeat": "repeat"}[run]
        result[prefix + "_tensor_file"] = f"{model}/{run}/{name}/tensors.safetensors"
        result[prefix + "_tensor_file_sha256"] = receipt["tensor_file_sha256"]
        result[prefix + "_image_sha256"] = receipt["image_sha256"]
        if "sha256" in receipt:
            result[prefix + "_trajectory_file_sha256"] = receipt["sha256"]
    return result


def check(model, name, checks):
    row = inputs(model, CASES[name])
    runs = (*PASSES, "repeat") if name == "sign" else PASSES
    recordings = {run: load(OUTPUT / model, model, run, name, row, checks) for run in runs}
    result = describe(model, name, row, recordings)
    pin = FIXTURES / f"{model}.json"
    if pin.exists() and summary.read_json(pin)["cases"][name] != result:
        raise ValueError(f"{model}/{name} differs from its published fixture")
    print(f"{model}/{name} verified", flush=True)
    if not result["reserved"]:
        for key in (*checks, "final_image"):
            print(f"  {key} RMSE {result['stages'][key]['reference_rmse']:.9g}")
    return result


def compact(path, data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        tmp.write(raw)
    Path(tmp.name).replace(path)


def fixtures():
    results = {}
    for model in MODELS:
        with suite(model) as checks:
            env = environment(model, "bf16")
            results[model] = dict(model=model, revision_format=1, environment=env,
                                  reference_profile=env["parameter_dtypes"],
                                  witness_profile=environment(model, "fp32")["parameter_dtypes"],
                                  teacher_forced=checks, distance_stages=[*checks, "final_image"],
                                  cases={name: check(model, name, checks) for name in CASES})
            if model == f.MODEL:
                for key in ("sigmas", "timesteps", "model_times_bf16"):
                    results[model][key] = f.INPUTS[key]
    for model, result in results.items():
        path = FIXTURES / f"{model}.json"
        if path.exists() and summary.read_json(path) != result:
            raise ValueError(f"Fixture changed: {path.name}")
    for model, result in results.items():
        path = FIXTURES / f"{model}.json"
        if not path.exists():
            compact(path, result)
        print(os.path.relpath(path, ROOT), f.digest(path))


def original(model, run):
    default = ROOT / "artifacts/accuracy-references" / model
    root = Path(os.environ.get("RESUT_G3A", default))
    manifest = root / "manifest.json"
    if f.digest(manifest) != G3_MANIFEST:
        raise ValueError("Unexpected G3a manifest")
    files = summary.read_json(manifest)["files"]
    folder = root / model / run / "pear"
    for filename in ("run.json", "tensors.safetensors"):
        path = folder / filename
        if f.digest(path) != files[str(path.relative_to(root))]["sha256"]:
            raise ValueError(f"G3a {model}/{run}/{filename} changed")
    return g.load_file(folder / "tensors.safetensors")


def compare(old, new):
    if old.keys() != new.keys():
        raise ValueError(f"Different observations: {old.keys() ^ new.keys()}")
    return {key: dict(rmse=rmse(a, new[key]),
                      identical=a.dtype == new[key].dtype and g.tensor_bytes(a) == g.tensor_bytes(new[key]))
            for key, a in sorted(old.items())}


def compat(model, checks):
    lock = os.environ.get("RESUT_GPU_LOCK")
    if not lock:
        raise SystemExit("Set RESUT_GPU_LOCK to the shared lock file")
    root = OUTPUT / "compat" / model
    report = {}
    row = inputs(model, PEAR)
    for run in PASSES:
        old = original(model, run)
        subprocess.run(["lockf", "-k", lock, "/usr/bin/time", "-l", sys.executable, "-B", "-u",
                        __file__, "run", model, run, "pear"], check=True)
        new, _ = load(root, model, run, "pear", row, checks)
        report[run] = compare(old, new)
        for key, result in report[run].items():
            print(f"{run} {key} RMSE {result['rmse']:.9g} identical={result['identical']}", flush=True)
    compact(root / "comparison.json", report)
    if not all(r["identical"] for stages in report.values() for r in stages.values()):
        print("Pear changed. Review comparison.json before continuing.", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run")
    run.add_argument("model", choices=MODELS)
    run.add_argument("precision", choices=(*PASSES, "repeat"))
    run.add_argument("case", choices=(*CASES, "pear"))
    verify = commands.add_parser("check")
    verify.add_argument("model", choices=MODELS)
    verify.add_argument("case", choices=CASES)
    commands.add_parser("compat").add_argument("model", choices=g.MODELS)
    commands.add_parser("fixtures")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.action == "fixtures":
        fixtures()
        return
    with suite(args.model) as checks:
        if args.action == "compat":
            compat(args.model, checks)
        elif args.action == "check":
            check(args.model, args.case, checks)
        else:
            if args.precision == "repeat" and args.case != "sign":
                parser.error("Only sign has a repeat pass")
            if args.case == "pear" and args.model not in g.MODELS:
                parser.error("Pear is only for G3a compatibility")
            root = OUTPUT / "compat" if args.case == "pear" else OUTPUT
            record(root / args.model, args.model, args.precision, args.case, checks)


if __name__ == "__main__":
    main()
