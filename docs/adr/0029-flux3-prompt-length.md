# 0029 FLUX 3 rendered prompt length and admission

This decision supersedes the prompt length and text charge in
[0028](0028-flux3-fp32.md) and the shared scalar bound in
[0003](0003-runtime-limits.md). The FP32 execution policy, seven image
sizes, 48 GiB default budget and wire byte limits stay in force.

## Count the input the model sees

The FLUX 3 service accepts up to **8,192 rendered tokens**. Encode the
whole user turn and assistant prefix together with the installed
tokenizer, with truncation and automatic padding disabled. Count the
result before adding padding. Never rewrite, trim or split the prompt
to fit. The same encoder serves admission, inference and reference
checks. Overlength input returns `invalid_input` at `/prompt` with the
actual count and maximum before enqueuing a job or opening weights.

Round the accepted count up to a multiple of 80, capped at 8,192 slots.
For example, 8,160 stays at 8,160 and 8,161 pads to 8,192. An actual
8,193 is refused before rounding. Text positions and masks continue
to distinguish real tokens from padding by extent.

## Reserve for the padded length

Let T be the padded length. The solo plan is the full conversion
(17,192,561,420 bytes), 13 GiB for widening, 4 KiB per output pixel,
**512 KiB per padded slot** and 384 MiB of allocator cache. Count
starting residency and apply normal eviction rules on switches.
Discovery checks the maximum T for `admissible_max_square`. Submission
uses the actual T so shorter jobs can fit a smaller configured budget.

The [FP32 sweep](../validation/N4-flux3-inference.md#long-prompts)
qualifies the maximum length at 1024². The same text encoder runs at
every image size. No supported smaller shape has more joint slots.
The largest solo plan is 37.39 GiB. The reserve covers the observed
growth of the joint blocks and the smaller, earlier text stage. The
quadratic Boolean mask is bounded at 64 MiB per copy. This evidence
assumes fused attention for the pinned 128-wide heads. Requalify if
the attention path, tensor lifetimes or maximum dimensions change.

## Compatibility before first publication

An English description that fits the model can exceed 16,384 Unicode
scalars. Allow up to 65,536 scalars in the shared request type, including
its copies in job snapshots. Both the CLI document and the encoded IPC
command including its envelope must still fit **65,536 bytes each**.
JSON escaping, multibyte text and metadata count against these bounds.
FLUX.2 and Z-Image retain the 16,384-scalar check in their profiles.
The wider field alone does not grant a larger model context.

Discovery advertises `max_prompt_tokens` for FLUX 3. Absent or null
means no rendered-token limit is advertised. Follow the
[unpublished revision 1 migration](0004-compatibility.md) for strict
readers. No evidence format or on-disk database layout changes.
