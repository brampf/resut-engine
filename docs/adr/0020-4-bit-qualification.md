# 0020 Share affine conversion and qualify the 4-bit profile

Requirements MOD-002/005, OD-04 and §2.

The 4-bit conversion uses the same pinned BF16 tensors, R3 selection, atomic
store transaction and Metal execution path as 8-bit. Klein uses 100 packed
matrices and Z-Image uses 270. The `mlx-affine-q4` revision 1 format uses
`.q4_codes`, `.q4_scales` and `.q4_offsets`. Each U32 word holds eight
unsigned codes, earliest input in the least significant nibble. A group of
64 weights has eight U32 words and one BF16 scale and additive offset.
The manifest records the recipe, active exceptions and the same pinned
source-list hash as ADR 0019. Verification checks the expected recipe,
tensor roster, shapes, canonical header and payload hashes. Each revision
occupies one conversion in a store root. Reference, 8-bit and 4-bit
campaigns use separate roots and serving epochs.

Conversion uses the additive CLI option `resut model convert --q4`.
Generation uses the existing `optimized` profile with explicit precision
`u4`. Discovery and effective denoiser weight precision use the same new
`u4` value. It describes the logical codes. The stored words are U32,
and the linear arithmetic boundaries stay BF16. Effective optimizations
include `affine_q4`. Existing revision 1 messages retain their meaning.
Clients validating 4-bit discovery or results need the updated schemas.
No mode substitution occurs. Admission uses verified converted bytes and
the existing workspace and cache reserves.

Schema 8 freezes pooled fixed-input ceilings and the R3 image protocol.
Free-running ceilings are diagnostics. The candidate requires
`RESUT_Q4_REVIEW=1` for 4-bit capability discovery and generation in a
review epoch. In a default epoch a 4-bit entry exposes no generation
profile, precision or admissible size. This keeps 4-bit outside default
serving until independent image review passes.
