# 0019 Gate the 8-bit profile before exposing it

Requirements MOD-002/005, OD-04 and §2.

Qualify the R3 affine representation on the Engine's pinned native MLX
0.32.2. The probe packs the selected BF16 transformer matrices on Metal
and uses the native transposed packed matrix product with group size 64.
The synthetic word, scale and offset match the published R3 observations
from MLX 0.32.5. Both models share this representation in the probe.
Klein uses the R3 selection of 100 block matrices. Dense weights and
the existing BF16 operators supply the control.

The probe uses the existing pipeline boundaries and recorded noise.
Fixed comparisons feed both modes the G3a BF16 boundary inputs.
The free trajectory feeds each mode its own prior output. This isolates
the quality gate before introducing a persistent format or public mode.

Klein exceeded the original frozen free-running ceilings on boat. The
qualification stop preserved the [original probe](https://github.com/brampf/resut-engine/tree/swift-migration-evidence/drafts/g8b).

The bounded follow-up found byte-identical packing on MLX 0.32.2 and
0.32.5 for all 100 Klein matrices and bit-identical output on their
captured first-step boat inputs. The host affine reconstruction also
matched the sampled outputs with BF16 rounding. Caption substitution
established sensitivity to BF16 conditioning. The exact R3 caption
contribution remains unresolved under the clean-room handoff.
[Measured failure and checks](../validation/RESULTS.md#g8b--8-bit-qualification-stopped).

## Production conversion and serving

Schema 7 records the user-approved regression guards. The store uses
the existing offline import and atomic conversion transaction. The new
`mlx-affine-q8` revision 1 conversion holds one packed U32 array and
two BF16 metadata arrays per selected matrix. Their suffixes are
`.q8_codes`, `.q8_scales` and `.q8_offsets`. BF16 acts as the quantizer
input, including the existing ties-to-even FP32 cast for Z-Image.
The offset is additive and the least significant byte is the earliest
code in each U32 word. There is one set of metadata per 64 weights in
each output row. The conversion manifest records the recipe, active
unquantized tensor names and SHA-256 of the sorted source asset list.
Each list line contains the pinned asset path, a space, the lowercase
asset digest and a newline. Existing per-file hashes bind the payloads.

The model store checks the expected recipe, exact tensor roster, types,
shapes, canonical header and payload hashes. It streams original assets
and packs one BF16 matrix at a time through the pinned MLX dependency.
An interrupted conversion stays outside the committed entry. Each
revision has one conversion per store root. Reference and optimized
campaigns select separate roots and daemon epochs. This keeps the
existing leases, model states and public schemas. No new dependency is
needed. BF16 serving continues to map the sealed Klein text weights as
specified in ADR 0016, including in an 8-bit entry.

The daemon validates the explicitly requested profile and precision against
the installed mode, and charges the verified converted shard lengths
with the existing shape-dependent workspace and cache reserves. Packed
linears consume BF16 activations on Metal. The effective denoiser weight
precision is U8 logical codes, with BF16 arithmetic boundaries. Existing
telemetry retains the prior measurement scopes.
