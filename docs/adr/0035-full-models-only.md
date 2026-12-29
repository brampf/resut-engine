# 0035 Serve full models and retain packed inventory

Accepted by the decision owner on 2026-12-29 for E7. Supersedes ADRs
[0019](0019-8-bit-qualification.md) and [0020](0020-4-bit-qualification.md)
and the packed conversion and serving provisions of
[0025](0025-model-management.md) and [0031](0031-hugging-face-cache.md).
The Engine serves the pinned full models with their established runtime
arithmetic. BF16 store conversion, direct Hub snapshots, native FP32
decoders, and [FLUX 3 product acceleration](0034-flux3-accelerated-products.md)
keep their existing behavior.

The Engine refuses requests to create or serve U8 and U4. Those modes
were the only generation users of the `optimized` profile. The profile,
precision values and recipes remain in revision 1 documents so clients
can read 0.4.0 results, manifests and evidence.

Capabilities, list and inspect report each retired conversion in
`installed_precisions` as `state: "error"`.
This existing state describes an installed version that cannot serve.
Its precision and source distinguish retirement from a BF16 verification
error. Disk usage is the logical size of the private conversion directory
including its manifest. The model stays available when BF16 is available.
Capability `precision`, `profiles` and the model-level
`admissible_max_square` describe BF16 with `reference`. Retired rows
omit `admissible_max_square`. Explicit precision removal can delete a
retired private version, including one in `converted/`.
Discovery and acquisition leave the retired files in place.

Macs with little memory lose the lower-memory option. At 512 × 512,
the prior daemon footprint was 9.75 GiB for full Klein versus 6.21 GiB
in 8-bit, and 22.16 GiB for full Z-Image versus 16.42 GiB in 8-bit.
The packed quality bars in [tolerances.toml](../validation/tolerances.toml)
are retired. The file remains the frozen record.
