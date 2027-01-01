# Limitations

What Resut Engine does not do, and where you should be careful.

## Scope

- **Text to picture only.** No photo editing, no reference pictures, no LoRAs (small add-ons for a style), no training, no video.
- **Five models at fixed versions.** Another version of the same model is refused, because we could not vouch for the result.
- **Apple silicon only.** There is no Windows, Linux or Intel version.
- **One picture at a time.** Further jobs wait in line. The Engine serves one person, not a team.
- **Source only.** You need Xcode to build it.

If you need any of this, look at broader tools such as
[Diffusers](https://github.com/huggingface/diffusers) or [MFLUX](https://github.com/filipstrand/mflux).

## Speed and memory

- Nearly all measurements come from **one Mac**, an M5 Pro with 64 GB. We do not know how other chips compare.
- The models are large. The Engine uses them at full size, so Macs with little memory may refuse larger pictures or whole models. We have not established a minimum.
- FLUX 3 is slow above 1920 × 1088. The fast calculation is not accurate enough there, so the Engine uses a slower one.
- The first picture takes longer. The model has to be read from disk, and checked the very first time.
- After a picture, FLUX.2 klein and Z-Image stay in memory for the next one. `resut stop` frees everything.
- At the peak, version 0.7 needs more memory than 0.5 for FLUX.2 klein and both Qwen models, and less for the others. [Numbers](performance.md#memory)

## Pictures

- **Very long descriptions are cut.** FLUX.2 klein and Z-Image read roughly the first 350 to 400 English words
  and ignore the rest. The Engine gives a warning when that happens.
- Models misunderstand things. Counting, left and right, and long lettering go wrong regularly.
- Z-Image can lose detail near the edges of very large pictures.
- A seed repeats a picture on the same Mac with the same Engine and macOS. Other versions can change details, and sometimes the background.
- Checks and visual reviews cover a small set of prompts, not everything you might ask for.

## Use

- The models can create misleading or offensive pictures. The Engine has no content filter. What you make and share is your responsibility.
- Each model's license applies to you. Two of the five allow research and evaluation only.
- We say where each part of the code comes from, and [how it was written without copying other engines](provenance/clean-room-process.md). That is a description of our process and not legal advice.
