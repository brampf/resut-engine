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

Klein exceeded the frozen free-running ceilings on boat. Keep the
probe isolated in [drafts/g8b](../../drafts/g8b), retain BF16 as the
serving precision and leave the conversion, admission and capability
decisions pending a user decision on G8b.

The bounded follow-up found byte-identical packing on MLX 0.32.2 and
0.32.5 for all 100 Klein matrices and bit-identical output on their
captured first-step boat inputs. The host affine reconstruction also
matched the sampled outputs with BF16 rounding. Caption substitution
established sensitivity to BF16 conditioning. The exact R3 caption
contribution remains unresolved under the clean-room handoff.
[Measured failure and checks](../validation/RESULTS.md#g8b--8-bit-qualification-stopped).
