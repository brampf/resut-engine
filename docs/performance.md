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

Seconds. The **next** and 2560 × 1440 times of FLUX.2 klein and Qwen-Image-2.1 Turbo are from Engine 0.7.2. All others are from 0.7.0. The other three
models calculate exactly as before. First pictures of these two take a little longer than shown.

| Model | 512², next | 512², first | 1024², next | 1024², first | 2560 × 1440 |
|---|---:|---:|---:|---:|---:|
| FLUX.2 klein | 3.03 | 3.91 | 9.36 | 10.16 | 37 |
| Z-Image Turbo | 5.40 | 7.92 | 23.43 | 25.60 | 111 |
| Qwen-Image-2.1 Turbo | 7.13 | 12.68 | 30.76 | 38.14 | 137 |
| FLUX 3 Image Klein | 12.73 | 14.58 | 51.55 | 53.25 | 484 (first) |
| Qwen-Image-2.1, 40 steps | 27.69 | 33.14 | 135 | 143 | 633 (first) |

"512²" means 512 × 512 pixels. The very first use of a model also checks all its files
once. That adds a few seconds.

Why is a picture with four times the pixels about four times as slow, and sometimes more? The
model splits the picture into small tiles and relates each tile to all others. Part of that work
grows with the square of the number of tiles.

## Compared with other tools

On 2 January 2027 we ran the same job through three programs with
[Resut Benchmark](https://github.com/brampf/resut-benchmark): FLUX.2 klein, 512 × 512, four
steps, the same full model files, the same prompt and seed.

| Program | Median | Fastest – slowest | Pictures | What the time includes |
|---|---:|---:|---:|---|
| **Resut Engine 0.7.2**, next picture | **3.22 s** | 2.71 – 3.27 s | 15 | Model already loaded |
| **Resut Engine 0.7.2**, first picture | **3.98 s** | 3.85 – 4.01 s | 3 | Loading the model with the service already running |
| MFLUX 0.24.0 | 4.11 s | 3.92 – 4.25 s | 15 | Starting the process and loading the model each time |
| Diffusers 0.43.0 with PyTorch | 9.33 s | 9.19 – 9.46 s | 15 | Starting the process and loading the model each time |

The same comparison one day earlier, with Engine 0.7.0: 2.49 and 3.88 seconds for the Engine, 3.98 for MFLUX and 9.25 for Diffusers. The Engine has
[traded some speed for accuracy](#more-exact-text-from-072) since.

How to read this fairly:

- **For a first picture, the Engine and MFLUX are close.** The comparison slightly favours us: MFLUX's time includes starting the program, while the Engine's service was already running. The Engine pulls ahead on further pictures, because it keeps the model ready.
- Each program was run from its command line, one picture per run. People who write their own Python programs can keep models loaded there as well, and we did not measure that.
- The versions of MFLUX and Diffusers are pinned for repeatability. Newer versions may be faster.
- The programs interpret a seed differently, so they draw different pictures. This compares speed and not quality.
- The three programs took turns in changing order, three rounds, with one unmeasured warm-up in each.
- An idle copy of the Engine's service was running on the Mac. It used no processor time, but Benchmark's own rules would ask for a cleaner machine, so we call this result descriptive.
- The table further up shows 3.03 seconds for the same model and size. That was another prompt and another series of runs. Differences of this size are normal.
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

## More exact text from 0.7.2

Since 0.7.2 two models read the prompt in 32 bits. [Why](accuracy.md#what-came-out) Median seconds for one more picture, versions alternating:

| Model | 512², 0.7.1 → 0.7.2 | 1024², 0.7.1 → 0.7.2 |
|---|---:|---:|
| FLUX.2 klein | 2.43 → 3.03 | 8.64 → 9.36 |
| Qwen-Image-2.1 Turbo | 6.75 → 7.13 | 31.38 → 30.76 |

Each value is the median of 4 to 15 pictures. The cost is 0.5 to 0.7 seconds with FLUX.2 klein and 0.3 to 0.4 with Turbo, at any size. At 1024² Turbo varies by
more than that from picture to picture, so it happened to look faster here. At 2560 × 1440 the difference no longer matters.
FLUX.2 klein also needs 0.3 to 0.5 GB more memory. The [plan](adr/0023-memory-budget.md) covers it. Turbo needs no more.

The second change for FLUX.2 klein, [exact step times and no rounding between steps](accuracy.md#what-came-out), cost no measurable time.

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
