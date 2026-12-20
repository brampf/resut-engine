# 0030 FLUX 3 image dimensions and admission

The Engine exposes a side range, a multiple and a maximum area in
revision 1. FLUX 3 previously rejected some pairs that satisfied all
three checks. Clients could not derive valid choices from discovery.

Use the same dimension and area checks for all three models. Remove
the separate list of pairs. For FLUX 3 the current bounds are 256 to
1536 on either side, in multiples of 16, and 1,572,864 pixels in total.
An invalid dimension or area returns `invalid_input` before tokenizer
access, weight loading or queueing. The existing schemas express all
three constraints. Other profiles keep their limits.

The [N5 sweep](../validation/N5-flux3-sizes.md) reached 1536×1024 before
the swap guard stopped further GPU work. Use the largest tested side
and area as the interim ceilings. This covers aligned intermediate
pairs and both orientations. Qualification is by sampled area and
aspect ratio. It makes no claim that every pair has been rendered.
Revisit the limits with the remaining landscape, portrait and square
measurements and visual checks.

This supersedes only the seven-size restriction in
[0029](0029-flux3-prompt-length.md). Keep the same FP32 model,
allocator policy, padded text charge and image workspace rate.
The full conversion, 13 GiB for widening, 4 KiB per pixel, 512 KiB per
padded slot and 384 MiB of allocator cache give a worst solo estimate
of 39.39 GiB at 8,192 slots. This is a plan, not a measured large-image
long-prompt peak. The running daemon rechecks residency and budget.
Discovery searches all aligned squares up to the smaller of the side
limit and the integer square root of the area cap. It reserves the
maximum prompt length. Jobs use the actual padded count and can fit a
smaller configured budget. No new shape, attention or decoding special
case is required.
