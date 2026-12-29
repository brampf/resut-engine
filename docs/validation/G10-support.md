# G10 source-release support and claims

| System | Evidence |
| --- | --- |
| Apple M5 Pro, 64 GB, macOS 27.3 | Reference system for the recorded workloads and faults |
| Other Apple Silicon chips, memory sizes and macOS versions | Unverified |
| Intel Macs and other operating systems | Outside the arm64 macOS source build |

The reference build uses Xcode 27.3 and its matching SDK and Metal
component. The historical package's OS floor does not establish a source
build or runtime compatibility floor.

The table covers the public surfaces of the source release.
A pure-tier result establishes behavior under its test inputs. Physical
and model results apply to the pinned runs in the named records.

| Surface and claim | Evidence | Tier and result |
| --- | --- | --- |
| README and CHANGELOG, local CLI, per-user daemon, explicit start, negotiated revision 1, lifecycle, job events, structured errors, bounded FIFO, durable job records | `live_transport_and_endpoint_lifecycle`, `every_fixture_agrees_with_its_schema_and_rust_type`; [public generation](RESULTS.md#g5c--public-flux-generation), [G9b faults](G9b-restart.md#physical-fault-trials-nfr-004) | Pure pass, physical/model pass in the recorded generation and fault trials |
| README security, private socket and owned paths, artifact inspect/export and no overwrite | `symlinked_root_components_report_private_path_error`, `artifact_export_cli_errors`, `destination_authorization`, `inherited_acl_cannot_expose_staging`, `rejects_source_and_written_integrity_failures`, `exports_once_and_preserves_every_existing_target`; [G9b disk full](G9b-restart.md#disk-full-during-export) | Pure pass, physical export fault and recovery pass |
| README and CHANGELOG, two pinned offline catalogs, explicit import, verified assets, APFS clone/copy, sealed conversion, verification receipts and rehash | [Klein store](G5a-model-store.md), [Z-Image store](G6a-model-store.md), `cross_volume_fallback_copies_verifies_and_seals`, `model_cli` and model-store unit tests, [G9b disk and store faults](G9b-restart.md#physical-fault-trials-nfr-004) | Pure and recorded model-store tier pass, including the damage cases |
| README quickstart and CHANGELOG, deterministic BF16 serving, supported models and reproducible measured workload | [Klein first PNG](RESULTS.md#g5c--public-flux-generation), [G6c switching and admission](RESULTS.md#g6c-two-model-daemon-serving), [G9b stress](G9b-restart.md#resource-stress-at-17) | Physical/model pass on the recorded seeds and workloads. The [G9c clean-account run](G9c-install-journey.md#clean-account-result) reproduced the Klein PNG digest with the former fixture package. The [G10 clean-account source build](G10-source-release.md#independent-clean-account-build) reproduced it again. |
| CHANGELOG, internal BF16 accuracy and reference tensors, Z-Image FP32 transformer cast | [G5b](RESULTS.md#g5b--flux2-klein-4b-bf16), [G6b accepted results](RESULTS.md#g6b-schema-5-decision-and-acceptance), [R2 witness](R2-zimage-fp32-gap.md) | Model pass against the frozen BF16 bars. The TF32-disabled FP32 residual is the separately accepted R2 limit. |
| README, CHANGELOG and live profile fields for U8 and U4 | [G8b](RESULTS.md#g8b--production-8-bit-quantization), [G8c](RESULTS.md#g8c--production-4-bit-qualification), [G9b stress](G9b-restart.md#resource-stress-at-17), `public_q8_daemon_acceptance`, `public_q4_daemon_acceptance` | Historical physical/model pass for production guards and image reviews. The earlier G8b Klein boat free-running ceilings were exceeded. |
| Capabilities `model`, `revision`, `state`, `tasks`, `profiles`, `precision`, `schedulers`, `optimizations`, `width`, `height`, `steps`, `guidance` | `every_fixture_agrees_with_its_schema_and_rust_type`, `public_two_model_daemon_acceptance`, `public_flux_2048_with_explicit_budget`, `public_z_image_2048_with_explicit_budget`, G8b/G8c serving | Pure structure and negotiation pass. Physical/model evidence for selected cases, including BF16 maximum size with explicit budgets. Ranges are input validation limits. Exhaustive combinations and packed-profile maxima are unverified. |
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
  Packed profiles could remain resident in the recorded 512² cohorts.
  [P4](P4-qhd.md) records BF16 generation at 2560×1440 and 1440×2560
  with default budgets, the timing exception and a known Z-Image
  [quality limitation at QHD](P4-qhd.md#independent-review).
  Earlier 2048² BF16 runs used 56 GiB for Klein and 61 GiB for Z-Image.
  [G9b restart](G9b-restart.md#resource-stress-at-17) · [G6c](RESULTS.md#g6c-two-model-daemon-serving).
- The same-build 8-bit and 4-bit cohorts show memory savings and warm time
  trade-offs for the measured workloads. The 8-bit warm slowdown remains
  an open follow-up. G8c used sequential 4-bit cohorts. Independent
  Benchmark 4-bit workload comparisons were deferred. Cold model loading
  performance and block-order effects remain open. [G8b](RESULTS.md#same-build-daemon-measurements-1) ·
  [G8c](RESULTS.md#same-build-daemon-measurements).
- Standard met the paired BF16 512² overhead budgets for both models.
  Research overhead stayed diagnostic and traces above the guaranteed bounds
  can drop observations. Measurements are bounded host spans and selected
  allocator counters. Metal kernel activity, individual allocator lifetimes
  and serving-time reference deltas are unavailable.
  [G9b completion](G9b-completion.md#instrumentation-results) · [ADR 0017](../adr/0017-observability-builds.md).
