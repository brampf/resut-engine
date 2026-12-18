# G9c local install kit and rehearsal

## Stage from a clean candidate

On the builder, prepare the pinned native inputs from the
[development instructions](engine-development.md#development-checks).
This procedure applies to the G9c candidate `88c5d22`, where the kit
command and the matching README still exist.
Confirm a clean milestone candidate. Run the normal package builder
through the kit command. The reviewer does not need the native setup.

```sh
./tools/native/preflight
. ./tools/native/env.sh
export CARGO_TARGET_DIR=build/target
unset RESUT_GPU_TESTS
tools/release/install-kit
```

The command stages under ignored `build/` and refuses to replace an
existing kit. Move a previous kit aside before building again. The
optional argument selects the name of the detached builder worktree
inside `build/`. The builder reuses the verified native inputs and a
local target directory. OpenSSL setup builds the hash-pinned upstream
3.6.3 command with static OpenSSL libraries under `build/`, including its
license and acknowledgements. No install step writes to system paths.

The base offer uses SemVer 0.1.0, sequence 1 and the clean candidate
commit. The upgrade uses SemVer 0.1.1 and sequence 2. A detached child
commit changes only the workspace version and its entries in
`Cargo.lock`. The binaries report that child commit and actual version.
It remains local and has no Git tag. Each offer assembles the four
variant entries emitted by the normal packager and signs the original
manifest bytes with the existing untrusted fixture key. Every archive
keeps its independently built provenance and exact digest. The public
pin is included. The private fixture key remains in the source checkout.

The kit includes a checksum list for all regular files, the standalone
verifier and OpenSSL, the activation helper and the README. Send the
checksum list digest to the reviewer through an independent authenticated
channel. Supply the Klein BF16 store separately and use the exact
revision and store files specified in the README.

```sh
cd "$kit"
shasum -a 256 SHA256SUMS
```

The helper implements the released layout and lifecycle calls with
system Ruby. It handles signed JSON selection, per-user transaction
ownership and recovery, checks the installed Metal library against the
reauthenticated archive, and reuses the CLI for daemon operations. This
avoids changing the CLI, verifier or package manifest contract. The
helper covers the stable 0.1.x layout and matching data formats. The
journal protects process interruption, including a failed start. A
power-loss and filesystem crash test is outside this rehearsal.

## Local observations

The initial code path rehearsal used the staged kit under ignored
`build/`, a fresh home and install/data/runtime roots, a separate local
copy of the pinned Klein BF16 store, and `env -i` with system PATH.
It used no executables or source files from the checkout outside the
kit. A preliminary one-package smoke test exposed an optional lease
field that the helper initially required. The kit run passed with that
field treated as optional.

The independent reviewer ran native preflight, setup, formatting, both
Clippy configurations and the full workspace suite outside the sandbox
on `b5ac680`. All 67 tests passed and 21 GPU/model opt-ins were ignored.
The BF16 mapped-view test passed there. The earlier sandbox run failed
because the sandbox denied Metal access.

The reviewer also reproduced a paste failure in interactive macOS
`/bin/sh` when `read` consumed the following pasted command. The revised
README accepts edited values in assignments and chains dependent commands
within each block. It records the model store path and reconstructs the
managed session after the shell closes. See PLAN for the follow-up
pseudo-terminal rehearsal and the exact kit candidate.

| Step | Local result and scope |
| --- | --- |
| Verify kit, tools and all archives | Checked the kit SHA-256 list. The copied verifier and OpenSSL ran. Verified all eight archive signatures, size and SHA-256. Extracted each only after verification and matched CLI, daemon and optional MCP digests. Minimal and Standard omitted MCP. |
| Portable bytes | Checked thin arm64 executable dependencies with `otool -L`, load commands with `otool -l`, paths in raw file bytes, and symlinks in the kit and extracted archives. The prior packages embedded developer paths. Rust and C/C++ prefix remapping, a colocated MLX Metal library and disabled developer-cache fallback removed the private paths. Metal compilation used a repository-local module cache. Mach-O library references were macOS system paths and there were no runtime search paths. |
| Install and configure | Standard 0.1.0 started its packaged daemon over the private Unix socket. CLI version, health and capabilities matched the receipt. The offline Klein rehash reported `available` at 30,058,708,839 bytes. The separately configured store contained no Z-Image conversion. Job list and model list returned normally. |
| Upgrade and roll back | Standard 0.1.1 became healthy after the switch. Verified rollback to 0.1.0 came back ready and left sequence 2 at the checkpoint. Re-offering 0.1.1 was rejected as `Replay`. |
| Recover and uninstall | Simulated an interruption after a link switch by supplying the corresponding recorded target state. Recovery authenticated both retained releases, restored the prior version and passed health. Uninstall stopped the daemon and removed both installed versions and the active link. Receipts, sequence 2, the model store and daemon data remained. |
| GPU and first PNG | The initial rehearsal covered socket transport, lifecycle and offline file verification. The package tier built the Metal library. The locally copied kit carried no quarantine attribute, so ad-hoc-signed binaries under Gatekeeper quarantine remain unqualified. Generation and PNG export are covered by the clean-account result below. |

## Clean-account result

The reviewer ran the journey on 2026-12-18 on the reference Mac (M5 Pro, 64 GB,
macOS 27.3) under a second, standard account without administrator rights or a
Rust toolchain. It used the `88c5d22` kit, whose `SHA256SUMS` digest is
`51cf2d55b753cceb026c9fe3185f218294ee32582e28ff4746329a60e6ce8300`, and private
copies of the kit and Klein BF16 store. A runner pasted the shell blocks of the
kit's README in order into an interactive `/bin/sh` with the documented minimal
environment. It filled in only the placeholders.

| Step | Result |
| --- | --- |
| Verify and check | Unedited placeholders were refused. The kit and all four variants of 0.1.0 verified. A changed Standard archive was refused with `SizeMismatch` (reviewer addition). |
| Install and generate | Standard 0.1.0 activated, the store rehashed and health was ready. The 256² pear PNG was generated on the GPU and exported. Its SHA-256 is `03355bb3d520294e141e9254b53c107001e435b8eb4d77feeedbd2e18fc49097`, identical to the recorded Klein BF16 CLI reference. |
| Upgrade and roll back | 0.1.1 became ready, then 0.1.0 after the rollback. Installing 0.1.1 again was refused with `Replay`. |
| Interrupt and recover | The reviewer killed a real activation after the link had switched to 0.1.1 and before its journal was cleared. A new shell restored the saved roots, and `recover` returned to 0.1.0 (reviewer addition). |
| Uninstall | The daemon stopped and the installed versions were removed. The exported PNG remained. |

The process tree was denied access to the development workspace, checkout
included, by a process sandbox with no other restrictions. Ordinary file
permissions between the two accounts would have allowed reading it.

This was the second attempt. The first passed every step through the replay
refusal, with the same PNG digest, and then stopped in the reviewer's
interruption test: a fixed delay let the activation finish before the kill.
The test was changed to act on the link switch. The kit was unchanged.

Not covered: files carrying the quarantine attribute under Gatekeeper, because
the kit was copied locally; the production download block, because no release
exists; the original-snapshot import, which ran only in the builder rehearsal;
and a full graphical login, because the session was opened from a terminal.
