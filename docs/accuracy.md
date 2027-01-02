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
| **Close enough** | Text numbers, every recorded step, decoder, final image | At each stage the Engine must be at least as close to the 32-bit witness as the 16-bit reference is |

¹ For FLUX 3 and both Qwen models, the Engine must make the same noise as the reference from the same seed. FLUX.2 klein
and Z-Image use a noise generator of our own choice, so the comparison with the reference starts from recorded noise.
Separate tests check that generator: its random numbers against published values, and its conversion into noise against
a more exact calculation. The largest error is below 4 units in the last digit a 32-bit number can hold.

We report the lead in **bits**. 0 means as close to the witness as the usual 16-bit program, +1 means half its error, +2 a
quarter. Below 0 the check fails. Distance here is the root mean square error, a kind of average in which large errors weigh more.
FLUX.2 klein must also meet its older [frozen limits](validation/tolerances.toml). [The exact rule](adr/0038-compute-and-accuracy.md#accuracy-rule)

**Did the rules ever change after a measurement?** Yes, and we prefer to say so. Only the owner could decide it, never an agent:

- On 6 and 14 December 2026, some limits for the Rust version were raised. [Cases and reasons](validation/tolerances.toml)
- For single Qwen comparisons that missed a limit, the limit stayed and the one value was accepted and recorded.
- On 30 and 31 December 2026, the Swift version got a new rule: be at least as close to the 32-bit witness as the Rust version was.
  The old limits had rewarded repeating another program's rounding errors. The new rule was chosen **after** seeing results,
  so it is weaker evidence than a limit fixed in advance. [Migration record](validation/SW-swift-engine.md)
- On 1 January 2027, the rule above replaced it, because the Rust version no longer exists. We already knew from development that the
  Engine would probably pass.

**Getting worse counts, too.** A model with a big lead could lose much of it and still pass. So the check also compares every point
with the last release and raises the alarm if more than half a bit is lost.

We tested that with a deliberate error: the decoder's result made 3% too strong. All four FLUX 3 pictures raised
the alarm. The three FLUX.2 klein pictures did not. Their normal rounding errors are larger, and the loss of about 0.1 bit was visible
but below the threshold. Checking each stage alone is sharper.

**So we also check every stage alone.** Each stage gets the witness's own numbers as input and is compared with the witness's
result. An error then shows where it starts and cannot hide behind another. This runs for all five models. It has no 16-bit
value to beat. It raises the same alarm when a stage loses more than half a bit against the last release.

## What came out

**All 50 test pictures pass.** We had 20 when 0.7.1 was released. For 0.7.2 we recorded
[30 more](validation/V1-more-pictures.md): a sign, a portrait, a panorama and a long description for each model. Two more per model, `night` and `market`,
were kept aside. Nobody looked at them or at their numbers until the release was ready, so nothing could be tuned for them.

This is the lead of 0.7.2 over the usual 16-bit program, in bits:

| Model | Pictures | Finished picture, lowest – highest | Lowest at any point |
|---|---:|---:|---:|
| FLUX.2 klein | 9 | 1.5 – 3.8 | 1.3 |
| Z-Image Turbo | 9 | 0.1 – 3.1 | 0.1 |
| FLUX 3 Image Klein | 10 | 1.7 – 6.7 | 1.7 |
| Qwen-Image-2.1 Turbo | 11 | 0.9 – 3.2 | 0.6 |
| Qwen-Image-2.1 | 11 | 0.8 – 3.6 | 0.4 |

**What the new pictures taught us.** With 0.7.1, FLUX.2 klein failed the shop sign: at four points the Engine was up to 13% further
from the witness than the 16-bit program. The older pictures had not shown that. Checking each stage alone pointed to the
text stage, which had by far the largest error in FLUX.2 klein, Z-Image and Qwen-Image-2.1 Turbo. So we calculated it in 32 bits:

- **FLUX.2 klein** got better at all 56 points after the text stage. The average lead of the finished pictures rose from 0.5 to 2.2 bits.
- **Qwen-Image-2.1 Turbo** got better at 117 of 162 points and in 7 of 9 finished pictures, from 1.7 to 2.3 bits on average. Pear
  and portrait lost some of their lead. They still beat the 16-bit program.
- **Z-Image** did not gain, so it stays as it was. Its remaining error comes from the drawing steps.

The price is 0.5 to 0.7 seconds per picture for FLUX.2 klein and 0.3 to 0.4 for Turbo. [Measurements](performance.md#more-exact-text-from-072)

**Then we looked for improvements that cost nothing.** FLUX.2 klein still rounded the picture to 16 bits after every step. It also told the
model a slightly wrong time in the drawing process, for example 0.8867 instead of 0.8884. The usual 16-bit program does the same. Fixing both, and one
rounding inside the attention step, raised the average lead from 2.2 to 2.6 bits and the weakest point from 0.6 to 1.4. The time did not change
measurably. Some changes did not help and were dropped:

- The same changes made Z-Image less accurate on average.
- Calculating only the big multiplications in 32 bits barely helped, because their inputs and results are still rounded. Going much further would
  need the whole drawing stage in 32 bits, as in FLUX 3. That costs time.

**Do not read too much into a single picture.** Tiny rounding errors can cancel out or add up over many steps. When we made the text
stage of Qwen-Image-2.1 much more accurate, one test picture improved and another got worse. That is why we
also look at every stage, and why we went from 20 to 50 pictures. The numbers do not rank the models either: each is compared
with its own reference.

How we got there:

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

A full replay needs the pinned models in the Hugging Face cache and the recorded references.
In `REFERENCES`, give each model a directory named after its `MODEL` below. It can be a symbolic
link to the reference directory in the table. Put the [six new recordings](validation/V1-more-pictures.md)
under `REFERENCES/variety/MODEL/PASS/CASE/`, with `bf16` and `fp32` as the two passes.

```sh
sh swift/build.sh
sh swift/Tests/accuracy.sh REFERENCES build/accuracy
```

Append model names to check only those models. Small pictures run first. The script locks the GPU
per case and writes separate JSONL files for full replay and single stages. To choose one, put
`--stage reference` or `--stage stages` before `REFERENCES`. A missing verdict or baseline shows as
`NOT RUN`. Only a clean pass returns zero.

For a release check, use `sh swift/Tests/accuracy.sh --reserved REFERENCES build/accuracy-release`.
This adds full replays of `night` and `market` without a baseline comparison. Their results are known since 0.7.2.

For a single case, start with the exact checks.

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
| All five models | `REFERENCES/variety` | `sign`, `portrait`, `long`, `panorama`, plus `night` and `market` with `--reserved` |

For GPU checks, run the command under `lockf -k "$RESUT_GPU_LOCK"` with `--stage reference` or `--stage stages`.
For the three original FLUX.2 klein cases,
`--stage isolated --stage-reference FOLDER` also checks each stage alone, on recorded inputs. `FOLDER` holds
one folder per case with the 32-bit recordings. Missing or changed files make the check fail. The comparison with the Rust version can only be repeated from the
[`swift-migration-evidence`](https://github.com/brampf/resut-engine/tree/swift-migration-evidence) tag.

More: [verification strategy](validation/verification-strategy.md) · [all records](validation/README.md)
