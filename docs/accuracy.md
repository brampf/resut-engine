# Accuracy: how we know it calculates correctly

An image model always produces *some* picture. A program with a mistake in it can still
draw a lovely pear, only not the one the model meant. Looking at pictures is
therefore not enough. This page explains what we do instead.

## The idea

Computers round. Most model weights are stored in a compact 16-bit format
(BF16), and every program rounds a little differently. So "identical to another
program" is the wrong goal, because the other program rounds too.

We need a better witness. For each test picture, an independent reference
([Diffusers](https://github.com/huggingface/diffusers) with PyTorch) calculates the same picture
twice: once in the normal 16-bit format and once in 32 bits, which is slower and much more
exact. We record the numbers between the stages. The 32-bit version is the witness.

Then we ask: **how far is the Engine from the witness?**

```mermaid
flowchart LR
  W["Exact 32-bit witness"]
  R["Usual 16-bit reference"] -. "distance to beat" .- W
  E["Resut Engine"] -. "our distance" .- W
```

## Two kinds of checks

| Kind | What | Rule |
|---|---|---|
| **Exact** | Word pieces, schedule of steps, sizes, starting noise¹ | Every bit must match. Any difference is a bug |
| **Close enough** | Text numbers, every recorded step, decoder, final image | The distance to the 32-bit witness must stay within a limit, normally fixed in advance |

¹ For FLUX 3 and both Qwen models, the Engine must make the same noise as the reference from the same seed. FLUX.2 klein
and Z-Image use a noise generator of our own choice, so the comparison with the reference starts from recorded noise.
Separate tests check that generator: its random numbers against published values, and its conversion into noise against
a more exact calculation. The largest error is below 4 units in the last digit a 32-bit number can hold.

**Did the rules ever change after a measurement?** Yes, and we prefer to say so. Only the owner could decide it, never an agent:

- On 6 and 14 December 2026, some limits for the Rust version were raised. [Cases and reasons](validation/tolerances.toml)
- For single Qwen comparisons that missed a limit, the limit stayed and the one value was accepted and recorded.
- On 30 and 31 December 2026, the Swift version got a new rule: be at least as close to the 32-bit witness as the Rust version was.
  The old limits had rewarded repeating another program's rounding errors. The new rule was chosen **after** seeing results,
  so it is weaker evidence than a limit fixed in advance. [The rule and its one exception](adr/0038-compute-and-accuracy.md#accuracy-rule)

## What came out

- For FLUX.2 klein, Z-Image and FLUX 3, version 0.7 had to be at least as close to the witness as
  version 0.5 at every recorded stage, in each of three measures. The two engines had the same inputs.
- FLUX.2 klein was closer in every required measure. Z-Image passed all 93 of its checks.
- For Qwen-Image, the same rule holds with one documented allowance. The decoders of both
  engines are already so exact, with differences around 0.0000003, that the order of two additions
  decided which one "won". There, staying far below the limit is enough.
- A newer, faster version can therefore also be the more accurate one. Less rounding does not have to cost time.

[Complete results and the failures before them](validation/SW-swift-engine.md)

## Looking at pictures, too

Numbers miss things that eyes catch. Every model and size that matters is reviewed side by side.
That review once stopped an otherwise fast method, because fine detail disappeared at large sizes.
Two correct engines can still draw slightly different pictures, such as another object in a
blurred background, because small rounding differences grow over many steps.

## What this does not prove

- We test a handful of prompts per model and not every possible one.
- All runs are from one Mac. Another GPU generation could round differently.
- It shows that the Engine follows the model. It says nothing about how good the model is.

## Check it yourself

Most checks need neither a model nor a GPU. Run them from the repository root. The lock file makes sure that
two test runs never disturb each other:

```sh
mkdir -p build
export RESUT_GPU_LOCK="$PWD/build/engine.lock"
sh swift/build.sh test
```

Set `RESUT_LOOPBACK_TESTS=1` as well to test downloads. The test data comes from your own Mac, not from the internet.

A full replay needs the model and recorded reference data, which is too large for this repository.
If you have both:

```sh
dev=build/swift/product/release/resut-dev
"$dev" verify --model "$MODEL" --snapshot "$RESUT_SNAPSHOT" \
  --reference "$RESUT_REFERENCE" --case "$CASE" --stage exact
```

| `MODEL` | Reference directory | `CASE` |
|---|---|---|
| `flux2-klein-4b`, `z-image-turbo` | Folder containing `manifest.json` | `pear`, `boat`, `pitcher` |
| `qwen-image-2.1`, `qwen-image-2.1-turbo` | Parent of the folder named after `MODEL` | also `repairs`, `native` |
| `flux3-image-klein` | Folder containing `flux3-image-klein` | also `repairs` |

Use `--stage reference` under `lockf -k "$RESUT_GPU_LOCK"` for the GPU part. For FLUX.2 klein,
`--stage isolated --stage-reference FOLDER` also checks each stage alone, on recorded inputs. `FOLDER` holds
one folder per case with the 32-bit recordings. Missing or changed files make the check fail. The comparison with the Rust version can only be repeated from the
[`swift-migration-evidence`](https://github.com/brampf/resut-engine/tree/swift-migration-evidence) tag.

More: [verification strategy](validation/verification-strategy.md) · [all records](validation/README.md)
