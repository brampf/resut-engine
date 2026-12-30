# Resut Engine
## Product requirements and engineering charter

| Field | Value |
|---|---|
| Document revision | 1.2 |
| Date | 2026-12-05 |
| Status | Product requirements baseline derived from consolidated baseline v1.2; amended 2026-12-18: source-only releases (section 13.1) |
| Product name | Resut Engine; claim: “Dreams made visible.” |
| Target platform | Native macOS on Apple Silicon; macOS 27 as initial development target |
| Reference system | Mac mini M5 Pro, 64 GB unified memory |
| License | MIT for original project code, subject to third-party license review |
| Language | English for all product artifacts and public interfaces |

## 1. Purpose and product identity

Build Resut, an independent, CLI-first local image-generation engine in Rust using MLX as the foundational tensor framework. Optimize for fast, correct, reproducible execution on Apple Silicon rather than broad model coverage. Adopt useful architectural concepts from Splash and Siliconed, without copying their implementations. Make the engine an instrumented research platform for agent-assisted optimization, while retaining a production build free of optional instrumentation.

The Engine delivers the Rust runtime, persistent daemon, CLI, public interface contracts, optional instrumentation and read-only MCP. Kherp and Lamadu are examples of external clients that can invoke the public CLI. Neither those applications nor changes to them are deliverables.

Use **Resut** as the umbrella name and the product identifiers in section 13. “Dreams made visible.” reflects the dream-related naming inspiration and makes no claim about generated output or name exclusivity.

### 1.1 Normative vocabulary and provenance

MUST / MUST NOT are mandatory for the indicated scope; SHOULD is a preferred implementation principle, deviations require an ADR; MAY is optional. P0 = first complete release baseline; P1 = subsequent capability milestone; P2 = later, independently approved work. A gate is a prerequisite to the associated implementation or release, not evidence that feasibility has already been established.

Requirement IDs are stable. Each requirement below has an observable acceptance criterion. **C** = confirmed by the user or prior project decisions; **D** = derived specification detail proposed here; **G** = feasibility-dependent gate. Derived details are actionable defaults for technical design, not independently user-approved decisions. Changes to confirmed requirements require explicit approval; do not silently substitute another architecture or model.

### 1.2 Success criteria

- Both initial model variants generate valid images locally through the same public CLI without Python, Rosetta, cloud inference or a graphical client.
- Persistent daemon operation avoids repeated model loading when the compatible model is already resident.
- Identical source commits produce verified Minimal and instrumented builds, with overhead measured through the public CLI by an external measurement harness.
- A frontier model can investigate a recorded run via local read-only MCP, correlate results with actual execution decisions and propose a falsifiable optimization.
- The repository can be built, tested, versioned and published independently as an MIT-licensed source project with documented third-party obligations.
- A developer can clone a tagged release from the official GitHub repository, build it from source with the documented tools and generate an image by following only the README.

No absolute seconds-per-image, maximum resolution, memory ceiling, speedup ratio, or quality score is claimed before measured baselines. Numeric release thresholds must be frozen during the validation gates, before evaluating candidate optimizations.

## 2. Scope and release boundaries

| Capability | P0 | Later scope |
|---|---|---|
| FLUX.2 Klein 4B distilled | Text-to-image, BF16 reference | Editing / references |
| Z-Image-Turbo | Text-to-image, BF16 reference | Model-specific validated extensions |
| Model weights | Pinned full model weights and established runtime arithmetic | Other weight formats require a new scope decision |
| FLUX.2 Klein 4B Base, Z-Image Base, FLUX.2 Klein 9B | Not required | Separate model enablement and license checks |
| Image editing, multi-reference conditioning, LoRA inference | Contract extension points, no false advertised support | P1, only where supported by model architecture |
| Training / fine-tuning | Architectural accommodation only | LoRA and parameter-efficient training first; other fine-tuning separately evaluated |
| Video | Architectural accommodation only | Separate feasibility and scope approval |
| Other capabilities | No workflow editor, cloud service, remote authentication infrastructure or full image editor | Inpainting, outpainting, ControlNet, upscaling, weight streaming, HTTP adapter only as justified |

On 2026-12-29 the decision owner retired Engine-produced 8-bit and 4-bit conversion and generation. See [ADR 0035](../adr/0035-full-models-only.md). No training runtime or video generation is required in P0/P1 by this document. FLUX.2 Klein 9B licensing is not assumed to be the same as 4B.

## 3. System boundaries and architecture

The diagram expresses logical boundaries. The CLI is a thin local daemon client. MCP ships with qualifying Engine variants and runs as an explicitly launched separate process. It reads committed Engine evidence and authorized, conforming external evidence bundles.

```mermaid
flowchart TD
  X[External clients] --> C[Engine CLI]
  C -->|local Unix domain socket| D[Persistent daemon]
  D --> R[Rust inference runtime]
  R --> M[Model-specific typed pipelines]
  M --> L[MLX and optional custom Metal operations]
  R -. optional instrumentation .-> T[Engine evidence store]
  T --> P[Read-only MCP process]
  A[Authorized external evidence bundles] --> P
  P --> F[Frontier model / coding agent]
```

### Architecture requirements

| ID | P | Origin | Requirement | Acceptance |
|---|---|---|---|---|
| ARC-001 | P0 | C | The Engine MUST use Rust for its runtime, orchestration, conversion, CLI and daemon and MLX as the tensor foundation. It MUST NOT reimplement a general-purpose tensor framework. *(rewritten for independence)* | Native arm64 build and generation; dependency inventory shows MLX backend. |
| ARC-002 | P0 | C | The Engine MUST have a standalone repository and release cycle and publish documented external interfaces. *(rewritten for independence)* | Build from its checkout alone; execute an external-client fixture through the public CLI. |
| ARC-003 | P0 | C | The Engine MUST use typed Rust model pipelines with shared execution abstractions, without a generic node editor or required declarative graph language. Separate model mathematics, weights, schedulers, VAE, conditioning, resource planning and operation backend. *(rewritten for independence)* | Both initial architectures execute through the common job interface, without model-specific branches in the daemon transport or protocol. |
| ARC-004 | P0 | D | Expose actual effective pipeline stages, dependencies and planner decisions in instrumented builds. Do not present an inferred graph as an observed trace. | Trace maps stage IDs to executed work and records selection rationale; unobserved internals marked unavailable. |
| ARC-005 | P0 | C | Remain extensible to training and temporal/video workloads without implementing them. | ADR identifies reusable model parameter, tensor, job and artifact abstractions; inference-only kernels have documented differentiable fallback strategy or limitation. |
| ARC-006 | P0 | C | The Engine MUST run natively on arm64 macOS without Python, Rosetta or cloud inference. Python MAY be used in isolated external reference tooling. *(rewritten for independence)* | Offline generation after provisioning on reference system; architecture inspection of the built binaries and process tree. |
| ARC-007 | P0 | D | Prefer public Apple APIs and capability-based dispatch. MLX is the default compute path; optional custom Metal, GPU/ANE partitioning or Core AI research may not replace MLX without approved scope change. | Capability report and fallback test; unsupported GPU paths rejected or mapped to documented supported paths. |

## 4. Engineering charter: clean room, licensing and decision records

The project adopts a disciplined clean-room workflow for model and engine implementation. Research can use scientific papers, public architecture documentation, model cards, configuration formats and independent black-box observations. Concepts from Splash and Siliconed are inspirational, not a license to transplant code or claim equivalent performance. MLX and other approved general-purpose libraries are normal dependencies, not targets of reimplementation.

| ID | P | Origin | Requirement | Acceptance |
|---|---|---|---|---|
| GOV-001 | P0 | C | Separate research/specification and implementation roles. Implementation agents receive sanitized functional/mathematical specs and permitted reference artifacts, not target source code, translated code or copied implementation tests. | Document role, inputs, access boundaries, agent sessions, source revisions and handoff hashes. Review sample implementation history against allowed inputs. |
| GOV-002 | P0 | D | Research agents may inspect relevant source where lawful and authorized, but must not pass expressive code, line-by-line pseudocode translations, screenshots of source or copied comments to implementers. Prefer published specifications and executable black-box reference tests. | Clean-room input register and reviewed handoff; flag prior exposure and unresolved provenance; do not label a compromised process verified clean-room. |
| GOV-003 | P0 | C | Original Engine code MUST be MIT licensed. Third-party dependencies and model assets retain their licenses. Do not bundle weights by default or distribute material with incompatible terms. *(rewritten for independence)* | The repository has LICENSE, notices and dependency/license inventory, with a rights review of everything in the published source tree and its history. Model manifest records license and source. |
| GOV-004 | P0 | D | Maintain versioned source register, ADRs, requirements traceability, build/test evidence and change log. Cite upstream document revision or commit and access date when used. | Every substantial algorithm/optimization ADR cites specification or experiment; unresolved decisions explicitly recorded. |
| GOV-005 | P0 | C | The Engine MUST take measurements before optimizing, using an external measurement harness through the public CLI. Do not mark an optimization successful without measured effect, reference and quality checks, and reproducible evidence. *(rewritten for independence)* | Candidate change has baseline, candidate commit, identical suite revision, results and explicit acceptance decision. |
| GOV-006 | P0 | D | Treat model and dependency licensing separately from code provenance; verify relevant license texts, notices, generated artifacts and any patent/usage restrictions before public release. | Release checklist signed off; unresolved material rights issue blocks release. |

A clean-room process is an engineering safeguard, not a guarantee of legal immunity or proof of non-infringement. Prior model training exposure cannot be reliably certified. Legal review is required if provenance or redistribution rights remain uncertain. Maintain physical/context isolation of agent sessions and do not give implementation agents the research source corpus. Public interface documentation and approved library APIs are permitted implementation inputs; the exact boundaries are recorded before implementation.

## 5. Engine: model catalog, conversion and lifecycle

Initial upstream identifiers (verify and pin immutable revisions at model registration): `black-forest-labs/FLUX.2-klein-4B` and `Tongyi-MAI/Z-Image-Turbo`. Include each model's required text encoder(s), tokenizer(s), transformer, VAE, configurations and scheduler semantics; model variant is not just the denoiser checkpoint. The upstream model card is not sufficient on its own to define a correct numerical implementation.

The [current pinned catalog](../../README.md#supported-models-and-cli-examples)
also includes FLUX 3 Image Klein and both Qwen-Image-2.1 models.
See the approved decisions for
[FLUX 3 product selection](../adr/0034-flux3-accelerated-products.md),
[Qwen Turbo](../adr/0036-qwen-image-turbo.md) and
[staged weight loading](../adr/0037-staged-direct-weight-reads.md).

| ID | P | Origin | Requirement | Acceptance |
|---|---|---|---|---|
| MOD-001 | P0 | C | Discover, register, inspect, download/import, validate, load, unload and remove local model variants using CLI. Support offline operation from validated local assets. | Import or download both initial model bundles; list capabilities; generate offline; remove only explicitly selected unreferenced assets. |
| MOD-002 | P0 | D | Record upstream repository, immutable revision, file SHA-256, component roles, shapes and dtypes, license, model/pipeline compatibility and conversion version. Retain revision 1 decoding of historical quantization metadata. | Reject corrupt or missing active shards and mismatched versions with precise errors. Published manifests remain readable. |
| MOD-003 | P0 | C | Implement Rust-native Safetensors ingestion and conversion into a documented MLX-compatible tensor representation using approved libraries. Do not execute arbitrary remote model code. | Convert pinned source model with repeatable tensor mapping; shape and tensor checks validate; no Python subprocess in own converter. |
| MOD-004 | P0 | C | Establish original-weight BF16 reference (or documented required higher precision for individual operations); specify all dtype/accumulator choices. | Stage-level comparison against an independent pinned reference; actual effective precision reported per component. |
| MOD-005 | P0 | C/G | Serve full pinned models. Refuse creation and execution of Engine-produced 8-bit and 4-bit variants without fallback. List and inspect retired private versions with their sizes and unavailable state. Support targeted removal of each without affecting BF16 or shared inputs. | Check refusal, legacy-slot visibility and deletion, BF16 discovery alongside retired versions, and revision 1 compatibility. *(amended 2026-12-29)* |
| MOD-006 | P0 | D | Keep original files immutable; atomic conversion/download completion, resumable downloads where supported, cache locking and checksum verification. | Interrupted conversion never appears as valid model; concurrent cache operations do not corrupt it. |
| MOD-007 | P0 | D | Configurable central local model cache; report disk use and referenced/resident state; no hidden download or model license acceptance. | CLI lists expected assets and size before explicit acquisition; offline missing model returns actionable failure. |
| MOD-008 | P1 | C | LoRA loading/application, image editing and multiple reference images exposed according to model capability; no implied support across all models. | Valid compatible adapter/reference input succeeds; incompatible architecture, invalid dimensions or unsupported editing task rejected. |
| MOD-009 | Future | C | Support future trainable parameter access, distinct adapter/checkpoint artifacts and differentiable MLX operation paths without requiring inference users to install training dependencies. | Architecture ADR and seam tests; no dummy training commands or claimed trainability. |
| MOD-010 | P0 | C | Offer Qwen-Image-2.1-Turbo as the recommended Qwen model alongside the base pin. Serve the pinned eight-step, no-guidance profile directly from the verified Hub snapshot. Widen Turbo decoder weights exactly from BF16 to FP32 and report stored and arithmetic types. | Check pin isolation, fixed schedule bits across sizes, input refusal, tokenizer parity, admission, switching, and revision 1 schema compatibility. Record Turbo GPU smoke and capacity separately from reference qualification. *(decision 2026-12-29)* |

## 6. Engine: runtime, scheduling and resources

### 6.1 Job and model states

A job is `queued`, `running`, `cancelling`, `succeeded`, `failed`, `cancelled` or `interrupted`. A terminal state is immutable. Cancellation of submitted work is cooperative at safe operation/stage boundaries; cancellation does not imply immediate termination of an in-flight GPU dispatch. A model is `absent`, `available`, `loading`, `resident`, `unloading` or `error`; residency is daemon-owned. These names and state transitions are proposed contract defaults, to be frozen at the interface design gate.

| ID | P | Origin | Requirement | Acceptance |
|---|---|---|---|---|
| RUN-001 | P0 | C | Persistent daemon owns MLX resources, model residency, job queue and execution. CLI clients can exit independently. | Multiple sequential requests from separate processes reuse compatible resident weights; daemon remains alive. |
| RUN-002 | P0 | C | Serial generation; asynchronous queue, bounded admission and FIFO default. One active inference job; no concurrent model mutation during execution. | Concurrent client submissions produce one running job and deterministic queued order; full queue reports actionable error. |
| RUN-003 | P0 | D | Support explicit model switching, safe unloading, orderly shutdown, queued and running cancellation, timeouts and durable terminal status. | Cancel queued/running jobs; subsequent job succeeds; daemon restart marks orphaned active jobs interrupted and does not silently replay them. |
| RUN-004 | P0 | C | Prioritize resident weights and fast execution within user-configurable memory budget. Estimate peak for chosen model, resolution, precision and pipeline before admission. | Infeasible request rejected before large allocations; planner records estimated peak, headroom and effective allocation strategy. |
| RUN-005 | P0 | D | Track live allocation ownership, allocator cache/reserved memory where available, unified memory pressure and observable swap activity. Core resource safety remains in minimal build. | Memory-pressure scenario leads to controlled failure or documented safe recovery, not unbounded allocations; distinguish current/peak/estimated counters. |
| RUN-006 | P0 | D | Avoid unnecessary materialization and host/device copies, exploit MLX lazy evaluation while enforcing synchronization at timing and lifecycle boundaries. | Profiling evidence supports operation boundaries; asynchronous submission time not reported as GPU completion time. |
| RUN-007 | P0 | C | Use model-specific scheduling, precision and hardware selection with explicit capabilities. Reject unsupported parameters rather than silently changing the workload. | Invalid resolution/step/precision cases fail; report effective settings and hardware path for every successful job. |
| RUN-008 | P0 | D | Safe model/embedding cache keys include model revision, weights/adapter identity, tokenizer, prompt and relevant conditioning/preprocessing/dtype configuration. Invalidate on changes and enforce bounds. | Repeated prompt test yields valid cache hit; altered model/adapter/conditioning cannot reuse stale embedding. |
| RUN-009 | P0 | D | Release intermediate tensors as soon as safe; maintain bounded resident caches; record expected retained vs released memory. | Repeated jobs and unload tests show no unacceptable growth under approved leak threshold; retained allocator pools identified. |
| RUN-010 | P2 | C/G | Parallel inference, alternate device partitioning and weight streaming require measured benefit, admission-control safety and quality validation. *(rewritten for independence)* | Separate design and controlled-measurement gate; no concurrent P0 generation. |

### 6.2 Optimization profiles

| Profile | Required behavior |
|---|---|
| `reference` | Faithful model implementation, documented scheduler and original precision; no approximation beyond declared reference arithmetic. Correctness baseline. |
| `optimized` | Retained as a revision 1 value for historical documents. Generation uses `reference`, which reports validated model-specific optimizations such as FLUX 3 FP32 product selection. |
| `experimental` | Explicit opt-in; potentially approximate or unstable techniques; report every effective change and warning. |

| ID | P | Origin | Requirement | Acceptance |
|---|---|---|---|---|
| OPT-001 | P0 | C | Advertise implemented profiles and report effective optimizations. Reserve historical or future profile identifiers in the contract. | Capability discovery lists usable profiles and a result identifies the actual execution settings. *(amended 2026-12-29)* |
| OPT-002 | P0 | C | Optimize for the best possible image quality at the highest speed the reference machine allows. An optimization that visibly damages images or exceeds a frozen tolerance MUST NOT be accepted, whatever it saves. Classify each optimization as numerically preserving within declared tolerance, precision-changing or algorithmically approximate; do not equate diffusion feature reuse with exact LLM speculative decoding. | Every optimization has a classification, reference tests, image comparisons and time/memory results. An external benchmark can measure improvements by running the same workload against different Engine versions or tags through the public CLI. No per-optimization switch is required. *(user, amended 2026-12-30)* |
| OPT-003 | P1 | C/G | Investigate model-specific Metal kernels, fusion, mixed precision and conditioning reuse after measuring bottlenecks. Feature caching/forecasting and alternate schedulers remain experimental until validated. | Ablation isolates each change and rejects regressions outside predeclared budgets. |
| OPT-004 | P0 | D | Future training should be possible through model math/parameter interfaces; optimize inference without permanently binding model architecture to packed immutable inference-only weights. | Design review documents differentiable operations, non-differentiable kernels and fallback/extension approach. |

## 7. Engine: public CLI and IPC contract

The CLI is the canonical integration surface. The Unix domain socket protocol, JSON/JSONL schemas, exit status, capability discovery and MCP schemas are owned and shipped by the Engine. They do not have an independent release or repository. A protocol/schema revision inside the Engine is allowed only as a compatibility discriminator; it is not a fourth product version.

### 7.1 Required command families (proposed arguments and subcommands; freeze at G4)

```text
resut --version --json
resut capabilities --json
resut hardware --json
resut start | stop | status
resut model list | inspect | import | download | convert | load | unload | remove
resut generate --request request.json [--detach] [--events jsonl]
resut job list | status | wait | cancel
resut maintenance {status|drain|lock|health} --json
resut metrics --json                 # available counters only
resut trace list | export            # instrumented build only
resut mcp                            # optional launcher for resut-mcp, read-only
resut-mcp                            # optional direct stdio entry point, read-only
```

`resut` is the canonical public CLI; `resutd` is the daemon executable launched by it. `resut-mcp` is a separate optional process within the Engine release; `resut mcp` may provide a convenient launcher. Never reserve or expose generic executable names such as `engine` as the public interface. Commands use stable documented noninteractive flags. A job ID is returned immediately for detached submission; `wait` or event streaming supports asynchronous consumers. A blocking call completes after output is finalized. Default human formatting is allowed; machine mode is mandatory for integration. Optional HTTP/OpenAI-compatible adapter is deferred and must not become a dependency of the P0 Engine.

### 7.2 Illustrative request and result (not final schema)

```json
{
  "task": "text_to_image",
  "model": "black-forest-labs/FLUX.2-klein-4B",
  "revision": "<registered immutable revision>",
  "prompt": "A detailed botanical illustration of a fern",
  "width": 1024,
  "height": 1024,
  "seed": 42,
  "profile": "reference",
  "parameters": {},
  "output_directory": "<authorized output directory>"
}
```

Result envelope contains job ID, state, outputs (path or artifact ID, MIME, dimensions, checksum), effective settings, warnings, engine/build identity and available measurements. Events carry job ID, sequence, timestamp, type and payload. Progress identifies stage and step where available; distinguish indeterminate phases from measurable progress. Model defaults (including steps, scheduler and guidance) must be taken from the pinned model specification and recorded; never impose one generic scheduler on every architecture. User-provided unsupported fields cause structured errors.

| ID | P | Origin | Requirement | Acceptance |
|---|---|---|---|---|
| API-001 | P0 | C | The Engine MUST provide a local persistent daemon accessible through its CLI via a Unix domain socket. Headless CLI operation requires no graphical client. *(rewritten for independence)* | CLI discovers, starts and stops its configured daemon and generates headlessly; unauthorized socket access denied. |
| API-002 | P0 | D | Machine mode stdout contains only documented JSON or JSONL; diagnostics go to stderr. Structured errors include stable code, message, retryability and context. | Contract fixtures parse all success/error/cancellation paths; no incidental logs on stdout. |
| API-003 | P0 | D | Define documented exit codes (proposed: 0 success, 2 invalid input, 3 unsupported, 4 unavailable, 5 execution failure, 6 cancelled/interrupted, 7 resource refusal); distinguish submission success from completed job success. | CLI contract tests assert codes and result envelopes; no ambiguous silent failure. |
| API-004 | P0 | D | The capability handshake MUST report Engine SemVer, supported interface revisions, models, tasks, parameter limits, feature set and build identity. Document how external clients declare supported compatibility ranges and determine compatibility before submitting work. *(rewritten for independence)* | A compatible older client operates; an incompatible client receives enough information for an actionable compatibility message before it submits a malformed request. |
| API-005 | P0 | C | The Engine MUST support model operations, generation, job management, cancellation, progress, outputs and effective configuration using the CLI. No client-only private endpoint is required or provided for these operations. *(rewritten for independence)* | Integration test exercises entire P0 workflow using public CLI only. |
| API-006 | P0 | D | Accept safe path arguments or authorized artifact IDs; no shell interpolation; bound request/event size and queue, timeout and disconnect handling. | Malformed request, path escape and metacharacter tests; client disconnect does not unintentionally cancel detached job. |
| API-007 | P0 | D | Document daemon lifecycle, lock and stale socket recovery, graceful shutdown, explicit autostart policy and per-user access. | Crash/restart and simultaneous-start tests; no duplicate daemon or arbitrary process termination. |
| API-008 | P0 | D | Keep essential job lifecycle/error/progress events in every build; detailed telemetry endpoints return unsupported or absent fields when compiled out. | Same generation contract passes on Minimal and Research variants. |
| API-009 | P2 | C | Optional HTTP adapter, disabled by default; local-only by default and separate security design before remote access. | No listening TCP socket in P0 default build; any later adapter passes equivalent public contract tests. |

## 8. Engine: compile-time instrumentation and read-only MCP

Distinguish functional state, safety checks and optimization-required bookkeeping from optional observational instrumentation. Removing instrumentation must not remove admission control, cancellation, residency logic or required metadata. A minimal build is not a promise that MLX itself contains no internal counters. The requirement concerns optional project-owned instrumentation, whose absence must be independently verified.

### 8.1 Build matrix

| Variant | `telemetry` | `profiling` | `diagnostics` | `mcp` |
|---|---|---|---|---|
| Minimal | off | off | off | off |
| Standard | on | off | off | off |
| Observable | on | off | off | on |
| Research | on | on | on | on |

Feature names are proposed. Use Cargo optional dependencies and conditional compilation. Profiling/diagnostics may require telemetry; `mcp` may depend on read-only evidence schema but MUST NOT force the daemon to collect metrics if it is independently built without them. Build supported variants via separate package invocations/isolated target directories where necessary to prevent workspace feature unification. The MCP executable is built with the Observable/Research variants and is not launched automatically. Variants built from one Git commit share the engine SemVer and carry different embedded build identities, never misleadingly identical binaries.

| ID | P | Origin | Requirement | Acceptance |
|---|---|---|---|---|
| OBS-001 | P0 | C | Optional telemetry, profiling, diagnostics and MCP must be removable at compile time. No project-owned measurement calls, trace allocations, optional threads or instrumentation-only dependencies in minimal runtime. | CI builds variants from same clean commit; dependency/feature tree, symbol or code inspection and runtime test confirm removal; report unavoidable dependency internals separately. |
| OBS-002 | P0 | C | Separate MCP process from daemon hot path; read-only evidence access; never required for generation. | Minimal runs without MCP binary; Observable runs without starting MCP; killing MCP does not interrupt inference. |
| OBS-003 | P0 | C | Runtime enable/disable and selective sampling of compiled-in collectors, bounded buffers and retention; failures/drop counts visible. | Toggle collectors without rebuilding; bounded instrumentation under stress; dropped events flagged. |
| OBS-004 | P0 | D | Standard telemetry includes run/stage times, queue wait, load/compile time, completed denoising step times, VAE and output encoding time, available process/MLX memory counters and cache behavior. | Known fixture trace has consistent IDs, units, timing boundaries and source/availability metadata. |
| OBS-005 | P0 | D/G | Profiling captures supported operation/kernel dispatch timing and allocation lifetimes; diagnostics captures optional tensor shape/dtype, summary statistics and reference deltas. | Compare trace against instrumented fixture and Apple profiling tools where available; unsupported data explicitly null/unavailable. No invented hardware utilization. |
| OBS-006 | P0 | D | Trace records effective execution decisions, selected hardware/precision, optimization toggles, model revision, build identity and evidence IDs. | Frontier reviewer can reconstruct an observed job's execution plan and link timing records to stages. |
| OBS-007 | P0 | D | Full tensors, prompts and images may contain sensitive local content. Avoid raw tensor snapshots by default; opt-in diagnostics, bounded size, retention and authorization. | Default trace has no full tensor dump; configured export/cleanup tests prevent unauthorized access. |
| OBS-008 | P0 | C | The Engine MUST verify overhead of Minimal, Standard, Observable and Research builds with an external measurement harness invoking the public CLI. Isolate collector cost and MCP idle and active query costs. *(rewritten for independence)* | Same-commit paired runs, actual active features recorded, output correctness checked, measured time and memory deltas reported. |
| OBS-009 | P0 | D | The Engine MUST embed Git commit, dirty state, toolchain, dependency lock identity, build profile, effective feature flags, compilation flags and binary digest in the manifest or associated build record. *(rewritten for independence)* | Engine `--version --json` plus manifest uniquely identifies artifact; external harness records the digest of the actual executed binary. |

### 8.2 MCP surface

Use local stdio transport and an approved Rust MCP SDK (candidate: official `rmcp`, REF-15). MCP is an evidence-reading interface, not a remote control surface. Its protocol implementation version is internal to the Engine release. Read-only means no launching jobs, executing commands, applying changes, downloading assets, deleting data or arbitrarily opening filesystem paths. External clients and frontier agents initiate experiments via explicit CLI calls separately.

| Tool family (names illustrative) | Readable evidence |
|---|---|
| `engine.capabilities`, `engine.build_info` | Features, versions, supported models, hardware paths |
| `runs.list`, `runs.get` | Run/job manifests, inputs subject to policy, status and provenance |
| `trace.timeline`, `trace.execution_plan` | Actual stages, dependencies, selected implementations, decision rationale |
| `trace.memory`, `trace.kernels`, `trace.tensor_stats` | Available memory events, operation timings, diagnostic values |
| `trace.cache_stats` | Cache metrics, invalidations, reuse decisions |
| `evidence.list`, `evidence.results`, `evidence.compare` | Explicitly authorized conforming external evidence bundles; comparison criteria and raw measurements |
| `artifact.get_image`, `artifact.describe` | Authorized image/artifact by ID, checksums and metadata; bounded responses |

| ID | P | Origin | Requirement | Acceptance |
|---|---|---|---|---|
| MCP-001 | P0 | C | The Engine MUST expose its own evidence and conforming, explicitly authorized external evidence bundles through read-only local MCP, explicitly launched as a separate process. *(rewritten for independence)* | MCP client lists tools and inspects a completed Engine run and compatible external results; no registered mutating tools. |
| MCP-002 | P0 | D | Paginate large results, filter by run/stage/metric, bound payload and return units, provenance and availability. | Query long trace without dumping entire tensor/log data; missing metric distinguishable from zero. |
| MCP-003 | P0 | D | Access only configured evidence roots and authorized artifacts; canonical path containment, reject traversal/symlink escapes; no secrets or arbitrary file reads. | Negative tests for unauthorized paths, tokens and untrusted result references. |
| MCP-004 | P0 | D | MCP MUST read snapshots or committed evidence without blocking inference writes, and MUST NOT implicitly trigger live diagnostic sampling. *(rewritten for independence)* | Concurrent querying and trace writes do not corrupt data; external measurement verifies active-query overhead. |
| MCP-005 | P0 | D | The Engine MUST own, version and publish the immutable external evidence bundle schema, version discriminators, portable artifact and checksum rules, and conformance fixtures for independent producers. MCP MUST read any authorized conforming bundle for a supported version, report unknown versions as unsupported, and MUST NOT guess parsing. *(rewritten for independence)* | Open a compatible independently produced bundle with the daemon stopped; reject unsupported future schema versions and invalid fixtures. Verify the published fixtures exercise both acceptance and rejection. |
| MCP-006 | P0 | D | MCP MUST provide sufficient correlated evidence for an independent reviewer to investigate a performance regression and reproduce recorded measurement inputs, explicitly reporting missing evidence. *(rewritten for independence)* | Reviewer acceptance exercise uses MCP alone for evidence retrieval, identifies supported bottleneck hypotheses, references run IDs and selects a reproducible follow-up experiment. |

The maintenance commands above serve users and external clients that replace a build or run controlled measurements. REL-014 defines the lifecycle requirements.

## 11. Evidence, persistence and data contracts

Proposed implementation uses SQLite for structured job and trace indexes and content-addressed filesystem objects for large artifacts. The Engine owns the mutable job/evidence store and the immutable external evidence exchange schema. Use logical artifact IDs and portable relative paths. MCP reads explicitly authorized bundles and committed Engine snapshots. Document supported schema revisions, migration or compatibility without a separate contract release.

| ID | P | Origin | Requirement | Acceptance |
|---|---|---|---|---|
| DAT-001 | P0 | D | The Engine MUST persist job ID, request and effective settings, status and artifact provenance in all builds. Only optional trace data is omitted in Minimal. *(rewritten for independence)* | Successful output survives daemon exit; Minimal manifest supports an external measurement harness. |
| DAT-002 | P0 | D | Evidence manifest links run/trial/job IDs, suite/model/build/environment identity, measurements with units/source, outputs and missing-data reasons. | Validate fixture and actual bundle; tampered or missing artifact detected by checksum. |
| DAT-003 | P0 | D | Atomic writes, schema revision handling, retention/cleanup, bounded disk use and recovery; no automatic deletion of user exports. | Crash recovery, old/unknown schema and disk-full tests; referenced artifacts retained. |
| DAT-004 | P0 | D | The Engine MUST export portable bundles with relative paths and exclude credentials or private absolute paths by default. Sensitive diagnostics require explicit opt-in. *(rewritten for independence)* | Copy bundle to a different root and open with MCP or an independent conforming reader; scan for leaked secrets. |
| DAT-005 | P0 | D | Document all units, timing clock, aggregation, availability (`null` plus reason), peak definition and sampling policy. | Schema fixtures distinguish zero, unavailable, estimated and measured values. |

## 12. Nonfunctional requirements

| ID | P | Origin | Requirement | Acceptance |
|---|---|---|---|---|
| NFR-001 | P0 | C | Optimize M5 family; support earlier Apple Silicon where verified. Initial development target macOS 27. Minimum supported OS and chip matrix established through testing, not marketing claims. | Reference-system physical tests; publish verified and unverified hardware/OS matrix; no claim of older-chip support without evidence. |
| NFR-002 | P0 | C | Reference correctness before speed. Numerical tolerances and quality gates are model/stage-specific, set before candidate evaluation. | Approved versioned tolerance file, independent reference results, invalid input and NaN/Inf checks. |
| NFR-003 | P0 | C | Performance improvements require repeated controlled measurements and no unacceptable quality/memory regression. | Before/after results with same suite and documented gate decision. |
| NFR-004 | P0 | D | Robust failure handling: no silently truncated successful output, uncontrolled retry, corrupt model cache or unbounded queue/storage. | Fault injection tests for OOM refusal, disk full, missing files, cancelled jobs and process crash. |
| NFR-005 | P0 | D | Local-only default, per-user Unix socket permissions, safe file access, no implicit network downloads, no arbitrary code execution from model files, no cloud telemetry. | Security tests and offline network/process inspection. |
| NFR-006 | P0 | C | The Engine MUST build and run as native arm64 code without Python. *(amended 2026-12-18)* | Inspect the architecture and dependency inventory of a clean source build and run it. |
| NFR-007 | P0 | D | Maintain modular Rust interfaces, bounded unsafe/FFI audited boundaries, pinned lockfiles, deterministic test fixtures, no fabricated metrics or success claims. | Code review, formatter/linter/tests, FFI safety notes, reproducible build instructions. |
| NFR-008 | P0 | C | Release-ready MIT GitHub repository with English documentation, versioning and changelog. Engine releases are source-only, so Apple Developer ID signing, notarization and update signing do not apply. *(amended 2026-12-18)* | Release checklist; no instruction to disable system-wide security. |
| NFR-009 | P0 | D | No unbounded logging or collector backpressure on inference. Document supported instrumentation overhead and measurement limitations. | Stress trace buffer and compare Minimal/Standard/Research; report loss and overhead. |
| NFR-010 | P0 | D | All public capability claims correspond to tested functionality. | The published support matrix lists supported model variants, features, precision, limitations and verified hardware. |

## 13. Repository and release organization

Repository `brampf/resut-engine». Public executables are `resut` (CLI), `resutd` (daemon), and optional `resut-mcp` (read-only MCP). Local data and socket namespace `de.brampf.resut.engine`.

The bundle identifier prefix is `de.brampf.resut`. GitHub owner is `brampf` and this repository stays private until the user decides otherwise. Do not register names or publish releases without authorization. Initial product version is `0.1.0`, tagged `v0.1.0`. The document revision is independent of the product version. Internal implementation names may remain descriptive; public executables and interfaces use the product names in this section.

```text
resut-engine/
  Cargo.toml, Cargo.lock, rust-toolchain.toml
  crates/{runtime,models,compute,model-store,conversion,daemon,cli,telemetry,mcp,contracts}/
  schemas/  tests/  docs/{requirements,adr,research,validation}/  .github/workflows/
  README.md  CHANGELOG.md  LICENSE  THIRD_PARTY_NOTICES.md  CONTRIBUTING.md  SECURITY.md
```

| ID | P | Origin | Requirement | Acceptance |
|---|---|---|---|---|
| REL-001 | P0 | C | The Engine MUST have independent SemVer releases and tags `vMAJOR.MINOR.PATCH`. The tagged source contains the CLI, daemon, public contracts, optional instrumentation and MCP. *(amended 2026-12-18)* | Compatible external clients continue operating across an Engine update without a synchronized release. Verify own tags and changelog. |
| REL-002 | P0 | D | Adopt pre-1.0 explicit compatibility policy: breaking public changes bump minor and document migration; compatible fixes bump patch; after 1.0 apply SemVer normal public API rules. | Changelog and compatibility table accompany every contract change. |
| REL-003 | P0 | D | The Engine MUST publish its CLI/IPC/MCP schemas, external evidence bundle schema and versioned fixtures with the Engine version and compatibility discriminators. Document supported ranges so consumers can pin compatible releases without source submodules. *(rewritten for independence)* | Public contract fixtures validate supported client and external evidence combinations and reject incompatible ones. |
| REL-004 | P0 | C | Engine releases MUST be source-only: an annotated SemVer tag and a GitHub Release with release notes in the official repository. The Engine MUST NOT publish binaries, installers or model weights. *(user decision 2026-12-18; replaces binary packages)* | The release page carries notes with no uploaded binaries. A Git clone of the tag builds as documented. GitHub’s automatically generated archives are unsupported build inputs. |
| REL-005 | P0 | D | The Engine MUST run standalone CI for unit, contract, integration, formatting/linting and feature-matrix checks, including a native Metal build of each variant from locked inputs. Physical Apple Silicon tests are required for real GPU/model performance claims; hosted runners cannot substitute. *(amended 2026-12-18)* | CI identifies physical tests; reference-system results gate the release. |
| REL-006 | P0 | D | The Engine README MUST document prerequisites, building from source, quickstart, supported models, compatibility, CLI examples, offline operation, updating and removing a build, reproducing external measurements, security boundaries and limitations. *(amended 2026-12-18)* | Independent reviewer follows the documented clean source build on an account without an existing checkout or build cache. |

### 13.1 Source-only releases

The user decided on 2026-12-18 that the Engine is released as source code for others to build, and that it ships no binaries. This replaces the earlier design of signed binary packages, release manifests, managed installation and update discovery.

A release is a tag on a reviewed commit whose required checks passed, plus a GitHub Release with notes. Users build a Git clone of the tag with the documented toolchain. GitHub's automatically generated source archives lack Git metadata and are unsupported build inputs. Dependencies keep their pinned versions and verified hashes. There is no Homebrew formula and no crates.io publication of the Engine; ordinary build dependencies from crates.io are allowed. Enable immutable releases where supported (REF-36). Model acquisition follows section 5.

No publisher signing key, signed metadata or updater exists. A user updates by checking out a newer tag and rebuilding. Shipping binaries later would be a new user decision that needs its own publisher authentication design.

| ID | P | Origin | Requirement | Acceptance |
|---|---|---|---|---|
| REL-007 | P0 | C | Withdrawn 2026-12-18 (user decision): Engine releases are source-only. The ID stays reserved. | None. REL-004 excludes uploaded binaries. |
| REL-008 | P0 | C/D | The Engine MUST build and test in GitHub Actions independently. A release tag MUST point to a commit on `main` whose required checks passed, and a published tag MUST NOT be moved or reused. *(amended 2026-12-18)* | The release record names the commit and its CI run. Repository rules protect release tags where available. |
| REL-009 | P0 | D | Withdrawn 2026-12-18 (user decision): Engine releases are source-only. The ID stays reserved. | None. There is no release manifest to verify. |
| REL-011 | P0 | D | The Engine MUST restrict workflow permissions, protect `main` and release tags where available, review publication, pin third-party Actions and keep credentials out of source and history. Builds record commit, toolchain, build flags, features and binary hashes in the build identity (OBS-009). *(amended 2026-12-18)* | Review shows least-privilege workflows, pinned Actions and no credentials or private data in the published tree and history. |
| REL-012 | P0 | D | Withdrawn 2026-12-18 (user decision): Engine releases are source-only. The ID stays reserved. | None. Releases are found on the GitHub Releases page; clients check compatibility through `--version --json` and capabilities. |
| REL-013 | P0 | D | A source build MUST run without root from a user-chosen location, with the CLI, daemon, Metal library and optional MCP kept together. Clients use an explicitly configured CLI path. Model store, job evidence and settings MUST stay outside the checkout and build output by default. *(amended 2026-12-18)* | Build two versions in separate checkouts and switch between them by CLI path. Rebuilding or deleting one leaves the model store, evidence and the other build intact. |
| REL-014 | P0 | D | The Engine MUST provide public lifecycle commands to report active and queued jobs, drain and stop gracefully, hold a lock that defers new work, and check CLI/daemon health. A controlled measurement session can hold the documented lock. Document data migration and supported version boundaries. *(amended 2026-12-18)* | Lifecycle fixtures exercise occupied and idle states, a held measurement lock, drain, health and restart after a crash. Replacing a build after a clean stop preserves data. |
| REL-016 | P0 | D | The Engine MUST document building a tagged release, updating to a newer tag, returning to an older tag and removing a build together with its data. Prerequisites and their sources are listed. *(amended 2026-12-18)* | Independent reviewer builds, updates, goes back and removes the Engine by following only the README. |
| REL-017 | P0 | C/D | The Engine MUST use section 13 identities in CLI help, docs, schemas and fixtures, and release independently via SemVer. *(amended 2026-12-18)* | A clean build produces `resut`, `resutd` and optional `resut-mcp` as appropriate, with no generic command-name collision or invented owner namespace. |

## 14. Validation methodology and acceptance gates

### 14.1 Numerical reference protocol

Research/specification team must produce a pinned, independently runnable reference fixture suite before own model implementation is accepted. Record exact upstream weights/configuration, independent reference version, preprocessing, token IDs, serialized initial noise, timestep/sigma schedule, guidance semantics, effective dtypes and layout transformations. Use selected intermediate tensors for text encoder, denoiser at specified steps, scheduler update and VAE; verify shape, dtype, finite values and meaningful deltas (absolute/relative errors, RMSE/cosine where appropriate). Include reference self-variation and numerical precision baseline, then define per-stage absolute/relative thresholds and final image criteria before comparing candidate outputs. Do not require bitwise equality across heterogeneous GPU implementations or call visually similar outputs mathematically equivalent. If stage fixtures cannot be obtained, record limits; do not waive P0 correctness gate silently.

### Verification strategy

[Proposed G3 verification strategy](../validation/verification-strategy.md) (repository path `docs/validation/verification-strategy.md`) describes the method to propose and freeze at G3.

### 14.2 Feasibility spikes (ordered)

| Gate | Question / experiment | Required evidence and exit condition |
|---|---|---|
| G0 | Clean-room process, dependency/asset licensing and permitted inputs | Approved provenance workflow, sanitized handoff, dependency and model license inventory; legal uncertainty recorded before source distribution. |
| G1 | MLX Rust backend on reference Mac | Native arm64 build; BF16 tensor ops, required attention/normalization, random noise, memory counters, synchronization, conversion and FFI safety demonstrated. If binding gaps exist, assess small Rust/C/C++ interop using approved MLX interfaces; no Python fallback for Engine. |
| G3 | Reference artifacts and thresholds | Both model specs, fixture inputs and versioned expected outputs; freeze tolerance and quality budgets and compare-mode eligibility. |
| G4 | Engine and external interface contracts | Freeze CLI/IPC and external evidence schemas, examples, compatibility policy, process/job state machine, paths/permissions, resource limits and published conformance fixtures usable by independent clients. |
| G5 | First BF16 pipeline | FLUX.2 Klein 4B distilled matches G3 reference within thresholds; complete CLI and independent measurements through it; no optimization before correctness. |
| G6 | Second architecture | Z-Image-Turbo passes same framework/gates without forcing generic pipeline rewrite; document model-specific capabilities. |
| G7 | Observability and overhead | Same-commit feature matrix, external measurements, MCP inspection, missing-metric policy and trace integrity verified. |
| G8 | Evidence-driven optimization | Qualify implemented optimizations with measured quality, memory and runtime effects and controlled comparison. Retain historical 8-bit and 4-bit evidence and retire those enforcement bars. *(amended 2026-12-29)* |
| G9 | Engine source build, compatibility and physical hardware | Reproducible build checks, native binaries from a clean build, actual reference Mac tests, licenses/notices and documented support matrix. |
| G10 | Source release readiness | A clean account builds a tagged commit and generates an image by following only the README. CI passes on the release commit. The published tree and history contain no credentials, private data or unlicensed material. The user approves publication. *(amended 2026-12-18)* |

### 14.3 End-to-end acceptance scenarios

| ID | Scenario | Required result |
|---|---|---|
| AT-01 | Clean native installation, offline local generation | Both initial models produce valid PNG through CLI; no Python/translation/cloud process. |
| AT-02 | Reference fixture verification | Both model pipelines pass frozen stage tolerances; failures traceable to stage/input. |
| AT-03 | Multiple clients | Separate clients submit jobs; one active; compatible weights reused; queue and terminal states correct. |
| AT-04 | Cancel, shutdown, restart | Queued/running cancellation safe; no partial success, daemon recovery documented. |
| AT-05 | Invalid request / memory refusal | Unsupported model parameters and infeasible allocations fail before execution; next valid job works. |
| AT-06 | Corrupt model / interrupted conversion | Invalid cache never marked available; successful retry verified by hash. |
| AT-07 | Full model and retired variant compatibility | Full weights pass the existing acceptance checks. Retired private variants remain discoverable and individually removable. Requests for them fail explicitly and historical comparison evidence remains readable. |
| AT-08 | Same-commit builds | All variants compiled; Minimal excludes optional dependencies/calls; functional contracts remain equivalent; overhead measured by external harness through the public CLI. |
| AT-13 | MCP read-only investigation | Frontier client finds run, execution plan, timings, evidence, external measurement results and image; cannot mutate jobs or read arbitrary paths. Reject unknown external bundle versions. |
| AT-14 | Missing telemetry | Minimal returns only available counters, with detailed telemetry unsupported or absent; external measurement reports available external metrics only, no false zeros. |
| AT-16 | Independent release | Engine builds and releases from its own repository; a compatible update works through an external client fixture and unsupported interfaces fail cleanly. |
| AT-17 | Resource stress | Repeat fixed workload and model switch within predeclared resource/thermal budgets; leak and swap evaluation documented. |
| AT-18 | Provenance and redistribution | Clean-room handoff audit, model licenses and third-party notices complete; no unauthorized weights or source included. |
| AT-19 | Optimization regression | Same suite/inputs and build controls; independently inspect baseline/candidate with accepted or rejected gate decision. |
| AT-20 | Training/video extensibility review | No implemented training/video commands; architectural extension rationale documents parameter access, differentiability, temporal tensors and resource/job boundaries. |
| AT-21 | Clean Engine source build | On an account without an existing checkout or build cache, the documented prerequisites and commands build the tagged source and generate an image. *(amended 2026-12-18)* |
| AT-22 | Compatible Engine transition | Rebuild from a newer tag and go back; models, settings and outputs are preserved, and an external client detects supported and unsupported versions. *(amended 2026-12-18)* |
| AT-23 | Supply-chain rejection | Pinned source and native build inputs with a wrong hash fail closed before use; `Cargo.lock` is enforced. *(amended 2026-12-18)* |
| AT-24 | Lifecycle recovery | Active/queued jobs or a held external measurement lock defer drain and stop as documented. A daemon crash or failed start recovers without corrupting data or mixing versions. *(amended 2026-12-18)* |
| AT-25 | Release review | The release commit passed CI and the reference-system checks, workflows are least-privilege and pinned, and the tree and history review is recorded. G10 failure blocks publication. *(amended 2026-12-18)* |
| AT-26 | Resut Engine identity | Checkout and builds use section 13 identities; documented CLI examples work against intended binaries, and MCP is absent in Minimal. |

## 15. Implementation order and agent handoff

The phases describe dependency order. Break technical design into small, independently verifiable tasks referencing requirement IDs.

| Phase | Deliverable | Gate / dependency |
|---|---|---|
| 0 | Engine local repository skeleton, engineering charter, provenance process, dependency and model research | G0 |
| 2 | Rust/MLX feasibility and sanitized numerical specs/fixtures | G1, G3 |
| 3 | CLI/IPC/job/evidence contracts, external schema and compatibility fixtures | G4 |
| 4 | FLUX.2 Klein 4B BF16 runtime, converter, daemon and CLI | G5 |
| 5 | Z-Image-Turbo BF16 integration and shared architecture verification | G6 |
| 6 | Optional instrumentation builds, read-only MCP, published portable evidence schema and fixtures | G7 |
| 7 | Validated optimizations and retained historical comparison evidence | G8 |
| 8 | Independent source release on GitHub, lifecycle fixtures and end-to-end Engine checks | G9, G10 |
| 9 | P1 editing, multi-reference, LoRA inference and future optimization investigations | Approved P0 baseline |

For every task: state requirements and inputs; produce focused implementation; run relevant tests; retain actual command/output evidence; update ADR, source register and changelog as appropriate; mark complete only when acceptance checks pass. Do not make broad unrelated refactors. Do not silently relax thresholds, substitute models, change provider configuration, fabricate measurements or claim tests executed on hardware that was unavailable. If blocked by missing hardware, data, access or unsupported functionality, record the precise reproduction command, expected result, observed result and remaining requirement IDs. Keep blocked items separate from completed ones.

Optimization loop: measure baseline through the public CLI with an external harness → inspect evidence via MCP → formulate hypothesis → isolate code change → rerun comparable measurements → evaluate numerical/quality/memory/performance gates → accept or revert.

Source exposure and role separation rules apply to follow-up coding agents too.

### Suggested bootstrap prompt (for local design/development agent)

> Use this document as the requirements baseline. Establish the standalone local repository and confirm the clean-room and licensing boundary. Review contradictions and unresolved gates, then establish architecture decisions, public contract fixtures, an ordered plan and feasibility experiments. Begin with external reference measurements and MLX feasibility. Use the independent P0 scope in sections 2 and 14; preserve acceptance thresholds and keep training, video and advanced optimization work gated. Use section 13 identities and maintain stable IDs, source records, changelog and traceable acceptance checks. Proceed in small, verifiable tasks without publishing.

## 16. Open decisions and risks

These are deliberately deferred technical design choices, not unresolved product scope that requires starting over. Record an ADR and evidence before committing to each implementation.

| ID | Decision / risk | Default or resolution |
|---|---|---|
| OD-01 | Identity and remaining release decisions | Resut and repository owner `brampf` are confirmed; `brampf/resut-engine` stays private until the user decides otherwise. Bundle identifier prefix `de.brampf.resut`; Engine local data/socket namespace `de.brampf.resut.engine`. The legal name review remains open. |
| OD-02 | MLX binding/FFI version, supported macOS minimum and older-chip coverage | G1/G9 physical validation; pin compatible dependencies. macOS 27 initial development target is a derived assumption based on prior project discussion. |
| OD-03 | Exact model revisions, shapes, resolution limits, defaults and numerical tolerances | G3 model-specific spec and fixtures; no universal hard-coded settings. |
| OD-04 | Full model and precision matrix, runtime conversion details and historical evidence | G8. Original assets remain immutable. Unsupported precision is refused without fallback. |
| OD-06 | API field names, exit codes, IPC framing, artifact policies and timeout defaults | G4 freeze and test contracts; examples in this document are proposed. |
| OD-07 | Memory headroom, queue bounds, thermal/recovery thresholds, leak tolerance | Use G1 and external reference Mac measurements through the public CLI; predeclare thresholds before trials. |
| OD-08 | Performance improvement targets and minimum quality budgets | G3/G5/G6 baselines, then approve targets before optimization. |
| OD-09 | Evidence schema and SQLite/filesystem implementation, retention, privacy | G4 design; immutable exchange; no shared writable DB. |
| OD-10 | Instrumentation availability, profiling perturbation and GPU/ANE metrics | G7 empirical tests; no guarantee of system-wide public utilization counters. |
| OD-11 | Clean-room legal adequacy, patents, dependency/model redistribution | G0/G9 review; do not certify legal immunity. |
| OD-12 | Future training, video, Core AI/ANE and weight streaming | Architectural accommodation only; separate feasibility scope and external measurement evidence. |
| OD-13 | Public release form | Decided 2026-12-18: source-only GitHub releases, no binaries, so no Developer ID signing or notarization. No Homebrew or crates.io Engine distribution. |
| OD-14 | Engine manifest signing and release discovery | Closed 2026-12-18: not needed for source-only releases. |
| OD-15 | Build location, CLI path and update contract | Source builds run from a user-chosen path (REL-013); protect external CLI paths, model store and evidence; no unmanaged process replacement. |

## 17. Source register (continuation of project discussion)

Sources below retain the previous discussion's REF identifiers where possible. Primary documentation/model cards were checked in earlier baseline revisions for the core implementation choices; inherited exploratory references are clearly marked and need pinning/revalidation before use in a clean-room specification. Links are research inputs for the research role only, not automatic permission for the implementation role to inspect target source. For each used source record immutable revision, access date, licensing and what information was extracted. No third-party code or model weights are embedded in this document.

| ID | Source | Use / status |
|---|---|---|
| REF-01 | https://github.com/incoai/splash | Verified public project description; inspiration for model-centric optimization; not code reuse. |
| REF-02 | https://github.com/gwenn-ha-dev/Siliconed/blob/main/docs/ENGINE.md | Verified public engine documentation; memory planning and external measurement candidate. |
| REF-03 | https://github.com/andreinknv/stable-diffusion.rs | Inherited exploratory candidate, not required dependency; revalidate before research use. |
| REF-04 | https://github.com/OminiX-ai/OminiX-MLX | Inherited exploratory candidate; research only. |
| REF-05 | https://github.com/vincenthz/image-forger | Inherited exploratory candidate; research only. |
| REF-06 | https://machinelearning.apple.com/research/exploring-llms-mlx-m5 | Verified Apple MLX support for M5 GPU Neural Accelerators; separate from standalone ANE; no diffusion speed claim. |
| REF-07 | https://developer.apple.com/core-ai/ | Inherited optional alternate compute research; no required dependency. |
| REF-08 | https://arxiv.org/abs/2503.06923 | Inherited TaylorSeer research lead; verify paper, applicability and quality before experimentation. |
| REF-09 | https://arxiv.org/abs/2411.19108 | Inherited TeaCache research lead; same caveat. |
| REF-10 | https://arxiv.org/abs/2508.02240 | Inherited confidence-gated forecasting research lead; revalidate identity and claims. |
| REF-11 | https://github.com/black-forest-labs/flux2 | Inherited official implementation reference; black-box research role, no source transplant. |
| REF-12 | https://huggingface.co/docs/diffusers/using-diffusers/reusing_seeds | Verified reproducibility caveats; same seed not sufficient. |
| REF-15 | https://github.com/modelcontextprotocol/rust-sdk | Verified official Rust SDK and stdio support. |
| REF-16 | https://modelcontextprotocol.io/specification/ | Inherited protocol reference; pin supported revision at G4/G7. |
| REF-17 | https://github.com/facebookresearch/GenEval2 | Inherited optional quality evaluator lead; not required or validated in this session. |
| REF-18 | https://github.com/zai-org/ImageReward | Inherited optional quality evaluator lead; same caveat. |
| REF-19 | https://github.com/ml-explore/mlx | Verified MLX project and unified-memory model; confirm exact release license. |
| REF-20 | https://github.com/oxiglade/mlx-rs | Verified unofficial Rust binding and MIT/Apache-2.0 licensing description; API coverage remains G1. |
| REF-21 | https://huggingface.co/black-forest-labs/FLUX.2-klein-4B | Verified initial 4B model card; Apache-2.0 label; verify all components and pinned revision. |
| REF-22 | https://github.com/Tongyi-MAI/Z-Image | Inherited official architecture reference, pin during research. |
| REF-23 | https://huggingface.co/Tongyi-MAI/Z-Image-Turbo | Verified initial model card; verify license and components at pinned revision. |
| REF-24 | https://semver.org/ | Verified SemVer 2.0.0. |
| REF-25 | https://keepachangelog.com/en/1.1.0/ | Inherited changelog convention. |
| REF-26 | https://doc.rust-lang.org/cargo/reference/features.html | Verified feature unification and conditional feature guidance. |
| REF-27 | https://ml-explore.github.io/mlx/build/html/usage/function_transforms.html | Inherited MLX differentiation reference; verify Rust binding support at future training spike. |
| REF-28 | https://ml-explore.github.io/mlx/build/html/python/nn.html | Inherited training parameter research reference, not Rust runtime dependency. |
| REF-29 | https://ml-explore.github.io/mlx/build/html/usage/compile.html | Inherited compilation research reference. |
| REF-30 | https://github.com/safetensors/safetensors | Verified published format documentation; approved dependency subject to license review. |
| REF-31 | https://doc.rust-lang.org/cargo/reference/resolver.html | Verified resolver guidance, separate invocations to avoid feature unification. |
| REF-32 | https://developer.apple.com/videos/play/tech-talks/111432/ | Verified Apple M5 GPU accelerator programming overview. |
| REF-33 | https://huggingface.co/docs/diffusers/main/using-diffusers/reproducibility | Verified current reproducibility documentation, complementary to REF-12. |
| REF-36 | https://docs.github.com/en/code-security/concepts/supply-chain-security/immutable-releases | Verified 2026-12-05; immutable assets/tags and release attestations. |
| REF-37 | https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/use-artifact-attestations | Verified 2026-12-05; workflow artifact provenance, supplementary to update authentication. |

## 18. Baseline limitations and author decisions

This baseline records requirements. Design, implementation, clean-room certification, licensing audit, physical verification and published performance claims remain future work. No namespace or trademark clearance or passed gate is established by this document. Do not invent identities, keys or a final visual identity.

Derived defaults include macOS 27, proposed command/state/exit-code and feature names, FIFO, immutable evidence bundle exchange and PNG for P0. Rust binding completeness, instrumentation overhead and hardware support remain gated. Interface evolution is owned by the Engine within its releases. Training and video remain future extensions.

### Revision history

| Revision | Date | Change |
|---|---|---|
| 1.0 | 2026-12-05 | 1.0 — split from consolidated baseline v1.2 (2026-12-05); Engine made independent; evidence-bundle schema ownership moved to Engine |
| 1.1 | 2026-12-29 | E7 retires Engine-produced 8-bit and 4-bit variants and preserves revision 1 document compatibility. |
| 1.2 | 2026-12-30 | The user confirmed and corrected OPT-002: optimizations never damage images, and improvements are measurable across Engine versions. The rollback switch, a derived default, is dropped. |
