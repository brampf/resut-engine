# Install

Resut Engine is published as source code. You build it once with Xcode. That takes
a few commands and no other tools, and nothing is downloaded while building.

## What you need

| | |
|---|---|
| Mac | Apple silicon. Tested on an M5 Pro with 64 GB of memory |
| macOS | 26 or later to run, with the macOS 27.3 SDK or later to build |
| Xcode | 27.3 or later, the full app, with the Metal Toolchain component. Swift 6.2 or later |
| Space | About 16 to 33 GB for each model. The Engine itself needs 7 MB |

Smaller Macs and other chips may work with lower limits. We have not tested them.

## Build

Use a Git checkout, because the build records the commit it was made from.

```sh
git clone https://github.com/brampf/resut-engine.git
cd resut-engine
mkdir -p build
export RESUT_GPU_LOCK="$PWD/build/engine.lock"
sh swift/build.sh
release="$PWD/build/engine-0.7.0"
sh swift/install.sh "$release"
"$release/resut" --version
```

`install.sh` copies the finished files into a **new** directory. Its parent must
exist. Choose any place you like, and keep the files in it together:

- `resut`, the command you use
- `resutd`, the background service
- `resut.build-info` and four `Resut_Resut….bundle` folders with the GPU programs and data they need

You can move the whole directory and add it to your `PATH`.

To check the build, run `sh swift/Tests/install.sh` and `sh swift/build.sh test`.
Neither needs a model.

`RESUT_GPU_LOCK` names a file that GPU tests use to take turns. Use the same path
in all checkouts on one Mac.

## Build variants

The standard build is right for nearly everyone. The others exist for measuring.

| Variant | Command | What it can record |
|---|---|---|
| Standard | `sh swift/build.sh` | Time and memory for each picture |
| Minimal | `sh swift/build.sh build --disable-default-traits` | Nothing |
| Observable | `sh swift/build.sh build --traits Profiling` | Also the time of each stage |
| Research | `sh swift/build.sh build --traits Diagnostics` | Also intermediate results |

Each command replaces the previous build output, so install one before you build the next.

## Update

1. Stop the running service with its own command: `resut stop`.
2. Back up your data if it matters to you (see below).
3. Build and install the new version into a new directory.
4. Start it with the new `resut`. Always use `resut` and `resutd` from the same build.

[Resut Studio](https://github.com/brampf/resut-studio) notices when a different build is
running. Point it to the new `resut` in its settings.

## Where your data lives

| What | Where |
|---|---|
| Models | Your shared Hugging Face cache, used directly by the Engine |
| Pictures and job history | `de.brampf.resut.engine` in Application Support in your user Library |
| Private model copies, only if you made any | The same folder, or `RESUT_MODEL_STORE_ROOT` |

**Keep the pictures you like.** The Engine's own folder is not an archive. Pictures there are deleted after
30 days, and the oldest go earlier when they fill more than 10 GiB. Exported copies are never touched.

`RESUT_DATA_ROOT` moves the Engine's folder. The Engine looks for models in
`HF_HUB_CACHE`, then `HF_HOME/hub`, then the normal Hugging Face folder.
Set these variables **before** starting the service, and do not put
the Engine's folder inside the cache.

## Remove

Stop the service and delete the directory you installed to. Delete the
`de.brampf.resut.engine` folder to remove pictures and history too. Models stay in the
Hugging Face cache, where other apps may be using them.
