"""Offline CPU checks for V1. Only local processors and existing pear recordings are needed."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import variety as v


class VarietyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v.torch.set_num_threads(1)
        v.torch.use_deterministic_algorithms(True)

    def test_prompts(self):
        self.assertEqual(v.RESERVED, {"night", "market"})
        self.assertEqual(len(v.CASES), 6)
        for model, count in zip(v.MODELS, (413, 409, 409, 423, 423), strict=True):
            with self.subTest(model=model), v.suite(model):
                for name, case in v.CASES.items():
                    row = v.inputs(model, case)
                    if name == "long":
                        self.assertEqual(row["token_count"], count)

    def test_compat(self):
        for model in v.g.MODELS:
            for run in v.PASSES:
                old = v.original(model, run)
                self.assertTrue(all(x == dict(identical=True, rmse=0) for x in v.compare(old, old).values()))
                changed = dict(old, final_image=old["final_image"] + 1)
                result = v.compare(old, changed)["final_image"]
                self.assertFalse(result["identical"])
                self.assertAlmostEqual(result["rmse"], 1)

    def test_z_schedule(self):
        scheduler = v.f.FlowMatchEulerDiscreteScheduler.from_pretrained(
            v.g3_snapshot(v.Z) / "scheduler", local_files_only=True)
        scheduler.set_timesteps(sigmas=v.Z_SIGMAS.copy(), device="cpu")
        old = v.original(v.Z, "bf16")
        for key in ("sigmas", "timesteps"):
            v.summary.verify_exact(key, getattr(scheduler, key), old[key])

    @staticmethod
    def replay(root, model, run, name, row):
        # Exercise publication on copies in a temporary tree. Never invoke a model.
        source = v.ROOT / "artifacts/accuracy-references" / model / model / run / "pear"
        dest = root / run / name
        shutil.copytree(source, dest)
        if model == v.Z:
            receipt = v.summary.read_json(dest / "run.json")
            receipt["inputs"]["sigmas"] = v.Z_SIGMAS
            v.g.write_json(dest / "run.json", receipt)
        if model in (v.q.TURBO, v.q.BASE_MODEL):
            v.g.write_json(dest / "inputs.json", dict(cases={name: row}))

    def test_publication(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.multiple(v, OUTPUT=Path(tmp)/"artifacts", FIXTURES=Path(tmp)/"fixtures",
                               CASES={"sign": v.PEAR}), contextlib.redirect_stdout(io.StringIO()):
            with v.suite(v.FLUX) as checks:
                root = v.OUTPUT / v.FLUX
                def interrupt(work, *args):
                    (work / "bf16/sign").mkdir()
                    (work / "bf16/sign/run.json").write_text("{}")
                    raise InterruptedError()
                with patch.object(v, "capture", interrupt), self.assertRaises(InterruptedError):
                    v.record(root, v.FLUX, "bf16", "sign", checks)
                self.assertFalse((root / "bf16/sign").exists())
                with patch.dict(v.CASES, night=v.PEAR), patch.object(v, "capture", self.replay):
                    for run in v.PASSES:
                        v.record(root, v.FLUX, run, "night", checks)
                    with contextlib.redirect_stdout(io.StringIO()) as output:
                        self.assertTrue(v.check(v.FLUX, "night", checks)["reserved"])
                    self.assertNotIn("RMSE", output.getvalue())
            for model in v.MODELS:
                with self.subTest(model=model), v.suite(model) as checks:
                    root = v.OUTPUT / model
                    with patch.object(v, "capture", self.replay):
                        for run in (*v.PASSES, "repeat"):
                            v.record(root, model, run, "sign", checks)
                    with patch.object(v, "capture", side_effect=AssertionError("not skipped")):
                        v.record(root, model, "bf16", "sign", checks)
            v.fixtures()
            v.fixtures()
            self.assertEqual(len(list(v.FIXTURES.glob("*.json"))), 5)
            for model in v.MODELS:
                raw = (v.FIXTURES / f"{model}.json").read_text()
                self.assertNotIn(str(v.ROOT), raw)
                fixture = json.loads(raw)
                case = fixture["cases"]["sign"]
                self.assertFalse(case["reserved"])
                self.assertEqual(case["reference_tensor_file_sha256"], case["repeat_tensor_file_sha256"])
                for key in fixture["distance_stages"]:
                    entry = case["stages"][key]
                    self.assertTrue(0 <= entry["channel_axis"] < len(entry["shape"]))
                    self.assertEqual(len(entry["witness_sha256"]), 64)
                    self.assertGreaterEqual(entry["reference_rmse"], 0)
            path = v.OUTPUT / v.FLUX / "fp32/sign/tensors.safetensors"
            with path.open("ab") as stream:
                stream.write(b"x")
            with v.suite(v.FLUX) as checks, self.assertRaisesRegex(ValueError, "checksum"):
                v.check(v.FLUX, "sign", checks)


if __name__ == "__main__":
    unittest.main()
