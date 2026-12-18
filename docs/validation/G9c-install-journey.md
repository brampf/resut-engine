# G9c local install kit and rehearsal

## Stage from a clean candidate

On the builder, prepare the pinned native inputs from the
[development instructions](engine-development.md#development-checks).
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
| GPU and first PNG | The initial rehearsal covered socket transport, lifecycle and offline file verification. The package tier built the Metal library. The locally copied kit carried no quarantine attribute, so ad-hoc-signed binaries under Gatekeeper quarantine remain unqualified. Generation and PNG export await the clean-account reviewer. |

Independent clean-account install and generation are pending. It is the
reviewer's first opportunity to exercise the exact README sequence with
the transferred kit, system Gatekeeper policy, GPU and an exported PNG.
