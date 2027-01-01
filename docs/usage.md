# Use the Engine

`resut` is the command you type. It talks to `resutd`, a service that runs in the
background and draws one picture at a time. In the examples, `$cli` is the path to your
`resut`, for example `cli="$PWD/build/engine-0.7.1/resut"`. Run them from the source directory.

Prefer an app? [Resut Studio](https://github.com/brampf/resut-studio) does all of this with buttons.

## Your first picture

```sh
"$cli" model download black-forest-labs/FLUX.2-klein-4B --plan   # what would be downloaded
"$cli" model download black-forest-labs/FLUX.2-klein-4B          # only if you don't have it
"$cli" start
"$cli" generate --request "$PWD/tests/fixtures/g5c/pear.json" --json > build/pear.json
```

The first use of a model checks all its files against known checksums, which
takes a few seconds per model. The result is a JSON document with the picture's ID. Use it to save the PNG:

```sh
id=$(jq -r '.outcome.outputs[0].id' build/pear.json)
"$cli" artifact export "$id" --directory "$PWD/build"
```

An existing file is never overwritten.

**Keep the pictures you like.** The Engine's own folder is not an archive. Pictures there are deleted after
30 days, and the oldest go earlier when they fill more than 10 GiB. Exported copies are never touched.

## Write your own request

A request is a small JSON file. This one draws a lighthouse:

```sh
cat > build/lighthouse.json <<'JSON'
{
  "request_revision": 1,
  "task": "text_to_image",
  "model": "black-forest-labs/FLUX.2-klein-4B",
  "revision": "e7b7dc27f91deacad38e78976d1f2b499d76a294",
  "prompt": "A white lighthouse on a rocky coast after a storm, warm evening light, long shadows.",
  "width": 1024,
  "height": 768,
  "seed": "000000000000002a",
  "profile": "reference",
  "parameters": { "precision": "bf16" }
}
JSON
"$cli" generate --request "$PWD/build/lighthouse.json" --json
```

| Field | Meaning |
|---|---|
| `model`, `revision` | The exact version of the model. [List](models.md) |
| `prompt` | What you want to see. Describe subject, place, light and style |
| `width`, `height` | 256 to 2560 pixels, in steps of 16 (32 for Qwen), at most 4,194,304 pixels in total |
| `seed` | 16 lowercase hexadecimal digits (`0–9`, `a–f`). Change it for a different picture, keep it to repeat one |
| `parameters` | `precision` is always `bf16`. [How the models use it](models.md). Leave `steps` out to use the model's default |

**Repeat a picture.** The same request gives the same picture on the same Mac and
Engine version. A new macOS or Engine version can change small details.

**Choose a good size.** 1024 × 1024 is a good start. Time grows a little faster than the
number of pixels. Limits for your Mac: `"$cli" capabilities --json`.

## Long jobs and progress

```sh
"$cli" generate --request FILE --detach      # returns a job ID at once
"$cli" job status ID
"$cli" job wait ID
"$cli" job cancel ID
"$cli" job list
"$cli" generate --request FILE --events jsonl # one progress event per line
```

Up to 16 jobs wait in line. `FILE` must be an absolute path.

## Example: try four seeds

```sh
for seed in 1 2 3 4; do
  sed "s/000000000000002a/000000000000000$seed/" build/lighthouse.json > "build/lighthouse-$seed.json"
  "$cli" generate --request "$PWD/build/lighthouse-$seed.json" --json > "build/result-$seed.json"
done
```

## The pictures in the README

All at 1024 × 1024. Use these prompts in a request like the one above.

| Picture | Model | Seed | Prompt |
|---|---|---|---|
| Fox | FLUX.2 klein | `0000000000000001` | A red fox curled up asleep in fresh snow beside a fallen birch trunk, soft morning light, shallow depth of field, wildlife photograph. |
| Lighthouse | FLUX.2 klein | `0000000000000002` | A white lighthouse on a rocky coast after a storm, warm evening light breaking through dark clouds, wet rocks, long shadows, waves in motion, landscape photograph. |
| Paper | FLUX.2 klein | `0000000000000002` | A layered paper cut illustration of a mountain valley at sunset with a small river, indigo, coral and sand colours, soft shadows between the paper sheets. |
| Owl | Z-Image Turbo | `0000000000000001` | Close-up portrait of a tawny owl on a mossy branch in a misty forest, detailed feathers, large dark eyes, soft diffused light, wildlife photograph. |
| Teapot | Z-Image Turbo | `0000000000000001` | A hand-made celadon teapot with fine crackle glaze on a dark walnut table, steam rising in a beam of window light, still life photograph. |
| Street | Z-Image Turbo | `0000000000000001` | A narrow old town street at night after rain, warm shop windows reflected in wet cobblestones, a cyclist passing by, cinematic photograph. |

## Build your own tool

Add `--json` to get one JSON document, or `--events jsonl` for a stream. Results go to
standard output and messages to standard error. The [published schemas](../schemas/README.md)
describe every document and every error code. Studio and Benchmark use only this interface.

Check `capabilities` first. It reports the version, the installed models and what fits into memory.

Two details for clients: `store_bytes` and `cache_bytes` separate private and shared model files, and
`cargo_lock_sha256` in `--version --json` keeps its old name but now contains the checksum of
`Package.swift`.

The Engine accepts requests only from your own user account. Exports need a directory you own.

There is no MCP server, the usual plug for AI assistants. Assistants that can run commands can use `resut` directly.

## Everyday commands

| Command | What it does |
|---|---|
| `resut start`, `stop`, `status` | Control the service |
| `resut model list` | Models, where their files are, and whether they are ready |
| `resut model inspect MODEL --revision SHA` | Check one model. Add `--rehash` to read all files again |
| `resut model remove MODEL --revision SHA` | Remove private copies. The shared cache stays |
| `resut prompt count --model MODEL --revision SHA < description.txt` | How many tokens your description uses, and how many the model allows |
| `resut hardware` | What the Engine knows about your Mac |
| `resut --help` | Everything else |

## Memory

A picture may use up to three quarters of your Mac's memory by default. Set
`RESUT_MEMORY_BUDGET_BYTES` before `resut start` to change this. If a picture would
need more, the Engine refuses it before drawing and says so. Use a smaller size, close
other apps, or choose a model that needs less. [Measured use](performance.md#memory)

## When something goes wrong

| Message or symptom | What to do |
|---|---|
| `resource_refused` | Something ran out, and the message says what. Memory: choose a smaller size or close other apps. Disk: free some space. Connections: close a client |
| `Warning: This model reads only the first 512 tokens …` | The picture is fine, but the end of your description was ignored. Shorten it, or put the most important things first |
| The model is not ready | Run `model inspect`. A file may be missing or changed |
| The command and the service do not match | Stop the service with its own `resut`, then start it again from one build |
| The Engine cannot see a model you have | The service was started with a different cache folder. Set the variable and restart |

## Privacy and safety

The Engine opens no network port. Only programs of your own user account can talk to the
service. It goes online only for `model download`. Prompts and pictures stay in your user Library.
