# Performance: speed and memory

All numbers on this page were measured on **one Mac**: Apple M5 Pro, 64 GB of memory, macOS 27.3.
Yours will be faster or slower. The comparisons between versions and tools are more useful than the
absolute times.

## Words we use

| Word | Meaning |
|---|---|
| **First picture** | The background service is running, but the model is not loaded yet. Time includes loading it |
| **Next picture** | Same service, same model, one more picture. Also called *warm* |
| **Median** | The middle value of all runs. One odd run does not distort it |
| **Full model** | Not shrunk to 8 or 4 bits. [Precision of each model](models.md) |

All times are what you would wait: from the command to the checked and stored PNG.

## Speed of each model

Seconds, Engine 0.7.0.

| Model | 512², next | 512², first | 1024², next | 1024², first | 2560 × 1440 |
|---|---:|---:|---:|---:|---:|
| FLUX.2 klein | 2.40 | 3.91 | 9.02 | 10.16 | 37 |
| Z-Image Turbo | 5.40 | 7.92 | 23.43 | 25.60 | 111 |
| Qwen-Image-2.1 Turbo | 7.03 | 12.68 | 30.06 | 38.14 | 134 |
| FLUX 3 Image Klein | 12.73 | 14.58 | 51.55 | 53.25 | 484 (first) |
| Qwen-Image-2.1, 40 steps | 27.69 | 33.14 | 135 | 143 | 633 (first) |

"512²" means 512 × 512 pixels. The very first use of a model also checks all its files
once. That adds a few seconds.

Why is a picture with four times the pixels about four times as slow, and sometimes more? The
model splits the picture into small tiles and relates each tile to all others. Part of that work
grows with the square of the number of tiles.

## Compared with other tools

On 1 January 2027 we ran the same job through three programs with
[Resut Benchmark](https://github.com/brampf/resut-benchmark): FLUX.2 klein, 512 × 512, four
steps, the same full model files, the same prompt and seed.

| Program | Median | Fastest – slowest | Pictures | What the time includes |
|---|---:|---:|---:|---|
| **Resut Engine 0.7.0**, next picture | **2.49 s** | 2.21 – 2.62 s | 15 | Model already loaded |
| **Resut Engine 0.7.0**, first picture | **3.88 s** | 3.84 – 3.95 s | 3 | Loading the model with the service already running |
| MFLUX 0.24.0 | 3.98 s | 3.91 – 4.18 s | 15 | Starting the process and loading the model each time |
| Diffusers 0.43.0 with PyTorch | 9.25 s | 9.17 – 9.49 s | 15 | Starting the process and loading the model each time |

How to read this fairly:

- **For a first picture, the Engine and MFLUX are close.** The comparison slightly favours us: MFLUX's time includes starting the program, while the Engine's service was already running. The Engine pulls ahead on further pictures, because it keeps the model ready.
- Each program was run from its command line, one picture per run. People who write their own Python programs can keep models loaded there as well, and we did not measure that.
- The versions of MFLUX and Diffusers are pinned for repeatability. Newer versions may be faster.
- The programs interpret a seed differently, so they draw different pictures. This compares speed and not quality.
- The three programs took turns in changing order, three rounds, with one unmeasured warm-up in each.
- An idle copy of the Engine's service was running on the Mac. It used no processor time, but Benchmark's own rules would ask for a cleaner machine, so we call this result descriptive.
- The table further up shows 2.40 seconds for the same model and size. That was another day and another prompt. Differences of this size between sessions are normal.
- We do not compare memory here. The three programs hold model files in different ways, and macOS counts them differently.

## Compared with our own earlier version

Version 0.5.1 was written in Rust on top of MLX. Both versions ran alternately on the same Mac.

| Model | 512², 0.5.1 → 0.7.0 | 1024², 0.5.1 → 0.7.0 |
|---|---:|---:|
| FLUX.2 klein | 13 % less time | 12 % less |
| Z-Image Turbo | 18 % less | 12 % less |
| Qwen-Image-2.1 Turbo | 27 % less | 16 % less |
| FLUX 3 Image Klein | 10 % less | 8 % less |
| Qwen-Image-2.1 | 12 % less | 11 % less |

Not everything got better. The first 512 × 512 picture with Qwen Turbo takes 12.7 seconds, up from 10.5.
[Full comparison](validation/SW-swift-engine.md#sw7--final-comparison-with-rust-051-2026-12-31) ·
[Earlier versions](https://github.com/brampf/resut-benchmark/blob/main/docs/improvements.md)

## Memory

Increase in use across the whole system at 1024 × 1024, above the idle Mac.

| Model | While drawing | Afterwards |
|---|---:|---:|
| FLUX.2 klein | 20.1 GB | 3.1 GB |
| Z-Image Turbo | 22.7 GB | 14.5 GB |
| Qwen-Image-2.1 Turbo | 17.9 – 20.8 GB | 0.4 GB |
| FLUX 3 Image Klein | 14.0 GB | 0.4 GB |
| Qwen-Image-2.1 | 19.9 GB | 1.9 GB |

These are single runs, so expect some variation. Compared with 0.5.1, the peak is lower for Z-Image and FLUX 3,
about 1 GB higher for FLUX.2 klein and 3 to 6 GB higher for the Qwen models.

**Why not use Activity Monitor?** The Engine lets the GPU read model files directly
where it can. Activity Monitor does not count such pages for the app, so it shows only
a few gigabytes. That looks wonderful, but it is not the whole truth. We therefore
measure what changes for the entire Mac.

## More exact text from 0.8

The development version reads the prompt in 32 bits for two models. [Why](accuracy.md#what-came-out) Median seconds, versions alternating:

| Model | 512², next, 0.7.1 → new | 1024², next, 0.7.1 → new |
|---|---:|---:|
| FLUX.2 klein | 2.38 → 2.87 | 8.98 → 9.09 |
| Qwen-Image-2.1 Turbo | 7.35 → 7.60 | 30.71 → 31.30 |

Each value is the median of 4 to 16 pictures. The text stage itself takes 0.5 to 0.6 seconds longer for FLUX.2 klein and 0.3 for Turbo, at any
size. At 1024² the total varies by more than that from picture to picture. FLUX.2 klein also needs 0.3 to 0.4 GB more memory. The
[plan](adr/0023-memory-budget.md) covers it.

A second change for FLUX.2 klein, [exact step times and no rounding between steps](accuracy.md#what-came-out), cost no measurable time:
2.95 before and 2.98 seconds after at 512², 9.17 and 9.06 at 1024².

## How we measure

- **Two sources.** The comparison with other tools comes from Resut Benchmark. The tables per model and version come from a small script that times the same commands.
- **Full jobs.** We time the same command a person would use and do not pick out the fast part.
- **Taking turns.** Versions alternate (A, B, B, A), so a Mac that warms up does not favour one.
- **A fresh start for each block**, then several pictures in a row.
- **Nothing else running.** GPU work takes turns through a lock file. Benchmark also records how busy the processor was with other things.
- **Speed after accuracy.** A faster version counts only once it has passed the [accuracy checks](accuracy.md) and someone has looked at the pictures.
- **Bad news stays in.** Failed attempts are in the [validation records](validation/SW-swift-engine.md).

## Measure your own Mac

```sh
time "$cli" generate --request "$PWD/tests/fixtures/g5c/pear.json" --json
```

Run it twice. The first time includes loading the model. The result also lists the Engine's own measurements.
For a proper comparison with statistics and a report, use
[Resut Benchmark](https://github.com/brampf/resut-benchmark).
