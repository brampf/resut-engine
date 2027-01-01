# G10 source-release support and claims

| System | Evidence |
| --- | --- |
| Apple M5 Pro, 64 GB, macOS 27.3 | Reference system for the recorded workloads and faults |
| Other Apple Silicon chips, memory sizes and macOS versions | Unverified |
| Intel Macs and other operating systems | Outside the arm64 macOS source build |

The reference build uses Xcode 27.3 and its matching SDK and Metal
component. The historical package's OS floor does not establish a source
build or runtime compatibility floor.

The table covers the public surfaces of Engine 0.5.1. See the
[release notes](0.5.1-release-notes.md#final-release-checks) for the final
candidate checks.
A pure-tier result establishes behavior under its test inputs. Physical
and model results apply to the pinned runs in the named records.

| Surface and claim | Evidence | Tier and result |
| --- | --- | --- |
| README and CHANGELOG, local CLI, per-user daemon, explicit start, negotiated revision 1, lifecycle, job events, structured errors, bounded FIFO, durable job records | `live_transport_and_endpoint_lifecycle`, `every_fixture_agrees_with_its_schema_and_rust_type`; [public generation](RESULTS.md#g5c--public-flux-generation), [G9b faults](G9b-restart.md#physical-fault-trials-nfr-004) | Pure pass, physical/model pass in the recorded generation and fault trials |
| README security, private socket and owned paths, artifact inspect/export and no overwrite | `symlinked_root_components_report_private_path_error`, `artifact_export_cli_errors`, `destination_authorization`, `inherited_acl_cannot_expose_staging`, `rejects_source_and_written_integrity_failures`, `exports_once_and_preserves_every_existing_target`; [G9b disk full](G9b-restart.md#disk-full-during-export) | Pure pass, physical export fault and recovery pass |
| Five pinned models from verified Hub snapshots or existing private BF16 stores. Explicit download for FLUX.2 and Z-Image. Authorized local acquisition for FLUX 3 and both Qwen pins. | [Hub cache](E5-cache.md), [Qwen base store](Q2-qwen-image-store.md), [Turbo verification](T1-qwen-turbo.md#publisher-verification), [G9b disk and store faults](G9b-restart.md#physical-fault-trials-nfr-004) | Pure and recorded model-store tier pass. [P7](P7-repeat-jobs.md#final-gpu-review) five-model switching passed. |
| README quickstart and CHANGELOG, deterministic BF16 serving, supported models and reproducible measured workload | [Klein first PNG](RESULTS.md#g5c--public-flux-generation), [G6c switching and admission](RESULTS.md#g6c-two-model-daemon-serving), [G9b stress](G9b-restart.md#resource-stress-at-17) | Physical/model pass on the recorded seeds and workloads. The [G9c clean-account run](G9c-install-journey.md#clean-account-result) reproduced the Klein PNG digest with the former fixture package. The [G10 clean-account source build](G10-source-release.md#independent-clean-account-build) reproduced it again. |
| CHANGELOG, internal BF16 accuracy and reference tensors, Z-Image FP32 transformer cast | [G5b](RESULTS.md#g5b--flux2-klein-4b-bf16), [G6b accepted results](RESULTS.md#g6b-schema-5-decision-and-acceptance), [R2 witness](R2-zimage-fp32-gap.md) | Model pass against the frozen BF16 bars. The TF32-disabled FP32 residual is the separately accepted R2 limit. |
| U8/U4 compatibility for retired private inventory and historical documents | [E7 decision](../adr/0035-full-models-only.md), [E7 review](https://github.com/brampf/resut-engine/blob/80d4d4f26e75ce8aa910667b29e450e4df78ea5e/PLAN.md#current-state) | Pure and recorded real-store checks cover visibility, refusal and targeted removal. Current generation uses full weights. |
| Capabilities `model`, `revision`, `state`, `tasks`, `profiles`, `precision`, `schedulers`, `optimizations`, `width`, `height`, `steps`, `guidance` and model license notices | [Schema contract](../../schemas/README.md#model-readiness-and-ownership), [FLUX 3 sizes](N5-flux3-sizes.md), [Qwen base sizes](Q4-qwen-image-qualification.md), [Turbo sizes](T1-qwen-turbo.md#measured-gpu-results) | Pure structure and negotiation pass. Physical/model evidence covers the recorded shapes and budgets. Admission depends on geometry, prompt and available budget. |
| Model optimization and loading | [P5 fusion](P5-fused-denoisers.md), [P6 FLUX 3 acceleration](P6-flux3-accelerated.md), [P7 staged reads](P7-repeat-jobs.md#final-gpu-review) | Physical/model comparisons apply to the measured cases. |
| Z-Image-Turbo terminal step and APFS cache-load recovery | [P8](P8-z-image-terminal-step.md), [E5 recovery](E5-cache.md#delayed-apfs-ctime-during-weight-loading) | P8 passed frozen G3a replay and PNG comparisons against 0.5.0. E5 passed synthetic shard and empty-cache CPU checks. |
| Independent Qwen-Image-2.1-Turbo reference | [T2 acceptance and replay](T2-qwen-turbo-qualification.md#review-replay-of-the-enforced-gates) | FP32 trajectory and isolated BF16 gates passed all five cases under the Turbo-only rule, with four capped native step-1 exceptions. Full BF16 trajectory distances and visual findings are reported separately. |
| Capabilities `admissible_max_square`, README and CHANGELOG admission, residency, verified file-backed Klein weights and allocator accounting | [G7a](RESULTS.md#g7a-store-evidence-and-lease-interfaces), [G8a](RESULTS.md#g8a-bf16-memory-reduction), `bf16_view_preserves_bits_and_lives_past_the_shard_handle`, `default_retention_leaves_headroom_without_lowering_solo_budget`, [G9d](G9d-residency.md), [G9b restart](G9b-restart.md) | Pure pass on planner and mapped bytes. Physical/model pass on measured default and explicit-budget workloads with normal pressure. |
| Capabilities `engine`, `discovery_revision`, `interfaces`, `limits` | `discovery_negotiates_compatible_and_incompatible_clients`, `live_transport_and_endpoint_lifecycle`, [resource limits](../adr/0003-runtime-limits.md) | Pure pass. Fields declare request/response/event bounds, queue and connection limits, and handshake, frame, RPC, startup, queue, job and drain deadlines. Scope does not imply a physical worst-case timing result. |
| README, live `interfaces.evidence_bundle` and schemas README, Draft 2020-12 contracts, standalone references, labelled fixtures, both evidence revisions, producer scope and optional additive fields | `every_fixture_agrees_with_its_schema_and_rust_type`, `discovery_negotiates_compatible_and_incompatible_clients`, `evidence_revision_2_conforms_and_dispatches`, `bundle_revisions_and_conformance_over_stdio`, [G7a evidence compatibility](RESULTS.md#evidence-bundle-compatibility) | Pure and independent external producer checks passed. The declared revision selects the reader. |
| README and CHANGELOG, read-only MCP protocol and pagination, authorized roots, metadata redaction and artifact integrity | [G7c](RESULTS.md#g7c--read-only-mcp-server), `resut-mcp` stdio tests; source variant executable checks | Pure pass and prior GPU/model independence checks. Live daemon capabilities keep `mcp_tools` empty because MCP is a separate stdio endpoint. |
| README external measurements, CHANGELOG lease and instrumentation claims, feature matrix and collector bounds | `measurement_and_maintenance_leases_defer_competitors_and_release`, `measurement_preserves_the_only_job_connection`, [G7b](RESULTS.md#g7b--instrumentation-build-variants-and-telemetry), [G9e](G9e-research-trace.md), [G9b completion](G9b-completion.md) | Pure and historical physical/model pass in recorded cohorts. G9e ranges preserve per-step durations. At capacity 128 the guaranteed Research bounds are Klein's full step range and Z-Image through 32 steps with all collectors on. |
| Source setup, clean CLI identity, variants and offline rebuild | [G10 checks](G10-source-release.md), [workflow](../../.github/workflows/ci.yml) | Local and [independent clean-account](G10-source-release.md#independent-clean-account-build) source builds pass. Hosted CI is pending. |

## Physical and performance limits

- Deliberate physical pressure refusal remains unqualified. The bounded
  G9b ramp stayed at normal pressure at its 8 GiB helper cap. G9d pure
  policy tests and the original physical stop are distinct evidence.
  Numeric CPU speed and scheduler limits were unavailable to the sampler.
  [G9b completion](G9b-completion.md#frozen-budget-coverage).
- The default reference budget is 48 GiB for individual jobs and 32 GiB
  for combined residency. Default BF16 switching in G9b evicted models.
  [P4](P4-qhd.md) records BF16 generation at 2560×1440 and 1440×2560
  with default budgets, the timing exception and a known Z-Image
  [quality limitation at QHD](P4-qhd.md#independent-review).
  Earlier 2048² BF16 runs used 56 GiB for Klein and 61 GiB for Z-Image.
  [G9b restart](G9b-restart.md#resource-stress-at-17) · [G6c](RESULTS.md#g6c-two-model-daemon-serving).
- Historical 8-bit and 4-bit cohorts record the memory and warm-time
  trade-offs of the retired modes. [G8b](RESULTS.md#same-build-daemon-measurements-1) ·
  [G8c](RESULTS.md#same-build-daemon-measurements).
- Standard met the paired BF16 512² overhead budgets for both models.
  Research overhead stayed diagnostic and traces above the guaranteed bounds
  can drop observations. Measurements are bounded host spans and selected
  allocator counters. Metal kernel activity, individual allocator lifetimes
  and serving-time reference deltas are unavailable.
  [G9b completion](G9b-completion.md#instrumentation-results) · [ADR 0017](../adr/0017-observability-builds.md).
