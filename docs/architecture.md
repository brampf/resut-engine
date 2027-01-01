# Architecture and trade-offs

This page explains how Resut Engine is put together, and why. You do not need to know machine
learning to follow it. Details and exact rules are in the [decision records](adr/).

## The big picture

```mermaid
flowchart TB
  subgraph clients ["Whoever wants a picture"]
    T["You, in Terminal"]
    St["Resut Studio"]
    B["Resut Benchmark"]
  end
  T & St & B --> C["<b>resut</b><br>command line tool"]
  C -- "private local connection" --> D["<b>resutd</b><br>background service"]
  D --> Q["Waiting line<br>and job history"]
  Q --> M["Model code<br>FLUX, Z-Image, Qwen"]
  M --> G["Metal and MPSGraph<br>on the GPU"]
  H["Hugging Face cache<br>checked model files"] --> M
  D --> P["PNG and its record"]
```

There are two programs. `resut` is short-lived: it sends a request and prints the answer.
`resutd` stays in the background, so that a loaded model is ready for the next picture.
They talk through a file-like local connection that only your own user account
can open. There is no network port.

All clients use the same public command line. Studio has no secret way in.

## What happens to your sentence

| Stage | In plain words | In technical words |
|---|---|---|
| 1. Check | Is the request valid, and will it fit into memory? | Schema validation, admission against a memory plan |
| 2. Read | The sentence becomes a list of numbers that carry its meaning | Tokenizer and transformer text encoder |
| 3. Start | The seed produces a field of random noise | Gaussian noise identical to the reference implementation |
| 4. Draw | In 4 to 40 steps, the model removes noise and a picture emerges | Diffusion transformer with an Euler solver |
| 5. Develop | The compact result becomes pixels | Convolutional VAE decoder |
| 6. Keep | The PNG is stored with a record of how it was made | Atomic write, checksum, provenance in SQLite |

Step 4 takes nearly all the time.

## The code

About 10,700 lines. It uses only what comes with macOS.

| Part | Job |
|---|---|
| `ResutContracts` | The public formats: requests, answers, errors |
| `ResutEngine` | Service, waiting line, history, model files, downloads |
| `ResutMetal` | A thin layer over the GPU, plus our own small GPU programs |
| `ResutModels` | The five models: text encoders, denoisers, decoders |
| `resut`, `resutd`, `resut-dev` | Command line, service, developer checks |

## Trade-offs

Every one of these could have gone the other way.

### Own code instead of a framework

Version 0.5 was written in Rust on top of MLX, Apple's open machine learning framework. It
worked well, and we kept it running next to the new one as a control until the last
comparison. We gained speed, far fewer dependencies and control over each rounding
step and each byte of memory. The price: every model is work. A framework gives you
hundreds of models. We have five.

### Apple's graph compiler for the heavy work, own GPU programs for the rest

We tried several ways to do the large multiplications.
[MPSGraph](https://developer.apple.com/documentation/metalperformanceshadersgraph),
part of macOS, was the best for the large pieces. It also uses the newest GPU hardware without us
writing code for each chip. Small operations, where a fixed memory limit matters more, run in our
own Metal programs. Core ML had no established way to use these models at full precision straight
from their files. [Decision](adr/0038-native-swift-engine.md)

### Full precision instead of compressed models

Compressed 4-bit and 8-bit models need less memory. They also draw different pictures. We
offered them, measured them and removed them. Resut is for people who
want what the model's authors published. Macs with little memory lose out.
[Decision](adr/0035-full-models-only.md)

### Accuracy before speed

The fastest multiplication for 32-bit numbers on the GPU is not quite a 32-bit one. Its errors are tiny, but
they lean in one direction, and over thousands of steps that adds up. For FLUX 3, the Engine measures this
lean on the GPU it runs on and corrects for it. Where the correction is not good enough, above
1920 × 1088, it uses a slower and more exact method. That is why FLUX 3 is slow at large sizes.

### Files used in place

Model files are 16 to 33 GB. Where macOS allows it, the GPU reads them directly from a
protected snapshot of the file, without a second copy in memory. macOS can drop such pages
when other apps need space. FLUX 3 and Qwen go further and keep only the part in memory that is
working: first the text encoder, then the denoiser. Reading again for every picture
costs a moment. For Qwen it means holding about 15 GB of model at a time and not 30.

### Saying no early

Before a job starts, the Engine adds up model, working memory and a reserve. If the sum
exceeds the budget, or macOS reports memory pressure, it refuses with a reason. A refusal is
annoying, but better than a Mac that stops responding. The estimate is cautious, so it
sometimes refuses a picture that might have worked. [Rules](adr/0023-pressure-aware-residency.md)

### One picture at a time

A single picture already keeps the whole GPU busy. Two at once would each take twice as long and need twice
the working memory.

### Fixed model versions

The Engine accepts one exact version of each model and checks every file. You cannot simply
drop in a fine-tuned variant. In return, a request and its seed describe a picture completely.

### Source instead of an app download

You build the Engine yourself. That takes longer than a download, and you can see what you run.
[Decision](adr/0024-source-releases.md)

## How it was written

AI agents wrote the code, under rules set by a person who made the decisions. Separate agents
researched, implemented and reviewed. Implementers worked from written specifications, published
papers and recorded numbers, and never opened the source of other image engines.
[The rules](provenance/clean-room-process.md) and [the log](provenance/sessions.md) are public.

## Where it came from

| Version | What changed |
|---|---|
| 0.1 | First version in Rust with FLUX.2 klein and Z-Image Turbo |
| 0.3 – 0.5 | FLUX 3 and Qwen-Image. Uses the Hugging Face cache directly. FLUX 3 twice as fast |
| 0.7 | Rewritten in Swift without outside packages. Rust removed |

[Changelog](../CHANGELOG.md)
