# 0027 FLUX 3 staged inference and admission

The served precision policy is superseded by [0028](0028-flux3-fp32.md).

[ADR 0037](0037-staged-direct-weight-reads.md) updates staged weight
loading.

N4 extends [0026](0026-flux3-local-store.md) and
[0023](0023-pressure-aware-residency.md). The reference profile selects
the native mixed-precision conversion. It uses BF16 for the language
model and transformer, FP32 schedule scalars with BF16 state, and FP32
for the decoder and pixels. The wire format requires numeric effective
guidance. Zero denotes the inactive input. Discovery omits the range
and requests that supply guidance are refused, including explicit zero.

Before queueing, verify the pinned tokenizer under the store lease and
encode the complete rendering without truncation. Charge padded length
and image area. Discovery uses the longest legal rendering for square
admission. Revision 1 cannot describe discrete width and height pairs,
so validate the measured list separately and return it on a mismatch.
Reuse the admitted activation allowance at dispatch and recompute the
residency decision against the live queue.

A resident handle retains paths and a tokenizer. Verification and handle
creation count as a load. Each request maps the sealed BF16 components
one at a time and evaluates the last dependent array before dropping the
stage. The FP32 decoder loads after the final update. A handle hit can
still incur file access and page faults. Keep the entire conversion in
the residency charge, including during switches and buffered fallback.
This intentionally overestimates retained weight bytes. Compare the
activation allowance with physical footprint too, since mapping and
MLX allocation accounting differ.

The shared mapping crate owns the existing read-only view and lifetime
boundary. Model math stays independent of the store and daemon. Shared
operations retain the old models' defaults for position, rounding and
precision. The new adapter selects its own values explicitly.
