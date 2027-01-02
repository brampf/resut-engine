<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
    <img src="docs/images/logo-light.svg" width="170" alt="Resut Engine logo, an open eye drawn in outline">
  </picture>
</p>

<h1 align="center">Resut Engine</h1>

<p align="center">
  <b>Turns a sentence into a picture, on your own Mac.</b><br>
  Written from scratch in Swift and Metal for Apple silicon.<br>
  No cloud, no Python, no third-party packages.
</p>

<p align="center">
  <a href="#try-it">Try it</a> ·
  <a href="#how-fast-is-it">Speed</a> ·
  <a href="#supported-models">Models</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="https://github.com/brampf/resut-studio">Studio app</a> ·
  <a href="https://github.com/brampf/resut-benchmark">Benchmark</a>
</p>

<p align="center">
  <img src="docs/images/fox.jpg" width="32%" alt="A red fox asleep in the snow beside a birch trunk">
  <img src="docs/images/lighthouse.jpg" width="32%" alt="A white lighthouse on a stormy rocky coast">
  <img src="docs/images/paper.jpg" width="32%" alt="A mountain valley at sunset in layered paper">
  <br>
  <img src="docs/images/owl.jpg" width="32%" alt="Portrait of a tawny owl on a mossy branch">
  <img src="docs/images/teapot.jpg" width="32%" alt="A celadon teapot steaming in window light">
  <img src="docs/images/street.jpg" width="32%" alt="A wet old town street at night">
  <br>
  <sub>All made with Resut Engine at 1024 × 1024. Top: FLUX.2 klein, about 9 seconds each.
  Bottom: Z-Image Turbo, about 23 seconds each. <a href="docs/usage.md#the-pictures-in-the-readme">Prompts and seeds</a></sub>
</p>

Resut Engine runs open image models such as FLUX, Z-Image and Qwen-Image locally.
You give it a description, a size and a number called a seed. It returns a PNG and
a record of exactly how that picture was made.

It is a command line tool with a small background service. If you would rather
click than type, **[Resut Studio](https://github.com/brampf/resut-studio)** is the
Mac app for it. If you want to compare versions or other tools yourself,
**[Resut Benchmark](https://github.com/brampf/resut-benchmark)** does that fairly.

## Why another image engine?

Good tools for this already exist. Most are built on large, general-purpose
machine learning frameworks, and they support far more models and features than
Resut does. We wanted to find out what happens if you go the other way: a few models,
one kind of computer, and every calculation in our own hands.

- **Small enough to read.** About 10,700 lines of Swift and Metal and no outside
  packages. The previous version, in Rust, pulled in 179.
- **Fast, without cutting corners.** Every model runs in full. There are no shrunken 8-bit or 4-bit
  versions, and a speed-up that visibly harms the picture does not ship.
- **Checked number by number.** We compare intermediate results with a more
  precise calculation of the same picture, not only the final image by eye.
  [How that works](docs/accuracy.md)
- **Careful with memory.** The Engine estimates what a picture needs before it
  starts. If it does not fit, you get a clear refusal and not a frozen Mac.
- **Made to be built upon.** Every command can answer in JSON with a
  [published format](schemas/README.md). Studio uses nothing else.
- **Yours.** Nothing leaves your Mac when you create a picture. Source is MIT licensed.

## How fast is it?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
  <img src="docs/images/speed-light.svg" width="720" alt="Seconds to one 512 by 512 picture with FLUX.2 klein. Resut Engine, next picture: 3.2. Resut Engine, first picture: 4.0. MFLUX: 4.1. Diffusers: 9.3.">
</picture>

For a first picture, Resut and [MFLUX](https://github.com/filipstrand/mflux) are close. Both have to load the
model, and MFLUX's time also includes starting the program, while our service was already running.
The real difference comes afterwards: the Engine keeps the model ready, and the other two start anew
for each picture, as they do from the command line. Inside a Python program of your own they could
keep the model loaded too.
[Conditions and ranges](docs/performance.md#compared-with-other-tools)

Here is every supported model on the same Mac (M5 Pro, 64 GB). Times are for one
more picture after the first, unless marked.

| Model | 512 × 512 | 1024 × 1024 | 2560 × 1440 | Extra memory while drawing¹ |
|---|---:|---:|---:|---:|
| FLUX.2 klein | **3.0 s** | **9.4 s** | 37 s | 20 GB |
| Z-Image Turbo | 5.4 s | 23 s | 1 min 51 s | 23 GB |
| Qwen-Image-2.1 Turbo | 7.1 s | 31 s | 2 min 17 s | 18–21 GB |
| FLUX 3 Image Klein | 13 s | 52 s | 8 min 4 s² | 14 GB |
| Qwen-Image-2.1 | 28 s | 2 min 15 s | 10 min 33 s² | 20 GB |

¹ Highest system memory above idle at 1024 × 1024. ² First picture after start.

Your Mac will differ. [How we measure, and what these numbers leave out](docs/performance.md)

## Supported models

| Model | Good at | Download | You may use it for |
|---|---|---:|---|
| [FLUX.2 klein 4B](docs/models.md#flux2-klein-4b) | Speed, everyday pictures | 16 GB | Anything, Apache 2.0 |
| [Z-Image Turbo](docs/models.md#z-image-turbo) | Fine surfaces and light | 33 GB | Anything, Apache 2.0 |
| [Qwen-Image-2.1 Turbo](docs/models.md#qwen-image-21) | Lettering, portraits, hands | 32 GB | **Research and evaluation only** |
| [FLUX 3 Image Klein](docs/models.md#flux-3-image-klein) | Lettering, detailed scenes | 20 GB | **Mostly non-commercial**, see its license |
| [Qwen-Image-2.1](docs/models.md#qwen-image-21) | The original 40-step Qwen model | 33 GB | **Research and evaluation only** |

The Engine contains no models. They come from their publishers through Hugging Face,
and each keeps its own license. If you already have one in your Hugging Face
cache, the Engine uses it where it is.

## Try it

You need an Apple silicon Mac with Xcode 27.3 or later. We have tested on 64 GB of memory.
Smaller Macs may refuse large pictures or models.

```sh
git clone https://github.com/brampf/resut-engine.git
cd resut-engine
mkdir -p build
export RESUT_GPU_LOCK="$PWD/build/engine.lock"
sh swift/build.sh
sh swift/install.sh "$PWD/build/engine-0.7.2"
cli="$PWD/build/engine-0.7.2/resut"

# Get FLUX.2 klein, about 16 GB. Skip this if you already have it.
"$cli" model download black-forest-labs/FLUX.2-klein-4B

# Start the background service and draw a pear.
"$cli" start
"$cli" generate --request "$PWD/tests/fixtures/g5c/pear.json" --json > build/pear.json

# Save the picture to the build folder.
id=$(jq -r '.outcome.outputs[0].id' build/pear.json)
"$cli" artifact export "$id" --directory "$PWD/build"
```

Next: [installation in detail](docs/install.md) · [your own pictures and more examples](docs/usage.md)

## The Resut family

| | What it does |
|---|---|
| **Resut Engine** (here) | Draws the pictures. |
| [**Resut Studio**](https://github.com/brampf/resut-studio) | The Mac app: describe a picture, choose a model, keep a history. |
| [**Resut Benchmark**](https://github.com/brampf/resut-benchmark) | Measures the Engine against earlier versions and other tools, and says when a result is not reliable. |

The Engine does not need the other two.

## How it works, in one minute

```mermaid
flowchart LR
  A["Your sentence"] --> B["<b>Text encoder</b><br>turns words into numbers"]
  S["Seed"] --> N["Random noise"]
  B --> D["<b>Denoiser</b><br>removes noise in 4 to 40 steps,<br>guided by the words"]
  N --> D
  D --> V["<b>Decoder</b><br>turns the result into pixels"]
  V --> P["PNG + record"]
```

The picture starts as pure noise. At each step, the model predicts what does not belong
in it. Nearly all the time goes into that middle part, which is why it got most of
the attention. The same seed starts from the same noise, so the same request
gives the same picture again on the same Mac and version.

[Architecture and the trade-offs behind it](docs/architecture.md)

## Good to know

- It creates pictures from text. It cannot edit photos, train models or load LoRAs, the small add-ons that teach a model a style.
- Five models at fixed versions, one picture at a time, Apple silicon only.
- You build it from source. There is no installer.
- Detailed results come from one Mac. Treat them as a reference, not a promise.

[All limitations](docs/limitations.md)

## Documentation

| | |
|---|---|
| [Install](docs/install.md) | Requirements, build variants, updating and removing |
| [Use](docs/usage.md) | Requests, progress, jobs, automation, examples |
| [Models](docs/models.md) | What each is good at, how to get it, licenses, sizes |
| [Architecture](docs/architecture.md) | How it is built and which trade-offs we made |
| [Performance](docs/performance.md) | All measurements and how they were taken |
| [Accuracy](docs/accuracy.md) | How we know the pictures are calculated correctly |
| [Limitations](docs/limitations.md) | What it cannot do and where it can go wrong |
| [How it was made](docs/development-process.md) | One person and several AI agents: roles, rules, mistakes, and how to try it |

For contributors: [requirements](docs/requirements/Resut_Engine_Requirements.md) ·
[decisions](docs/adr/) · [validation records](docs/validation/) ·
[origin of the code](docs/provenance/clean-room-process.md) · [plan](PLAN.md) · [agent instructions](AGENTS.md)

[Changes](CHANGELOG.md) · [MIT License](LICENSE) · [Notices](THIRD_PARTY_NOTICES.md)
