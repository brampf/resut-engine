# 0030 FLUX 3 image dimensions and admission

Revision 1 exposes a side range, a multiple and a maximum area. A
separate list of FLUX 3 pairs left clients unable to derive valid
choices. Use the same geometry for all three models and remove the
list. Accept **256 to 2560** on each side in multiples of **16**, up to
**4,194,304 pixels**. Return `invalid_input` for dimension or area
errors before tokenizer access, weight loading or queueing. The
existing schemas express all three constraints.

The [N5 sweep](../validation/N5-flux3-sizes.md) includes both QHD
orientations and the largest square. Inspection found no systematic
breakdown at the edges or duplication with increasing area. The
qualification samples scenes and shapes. It cannot guarantee prompt
fidelity or visual quality at every aspect ratio.

## One plan for nonconcurrent stages

This supersedes the size list and image charge in
[0029](0029-flux3-prompt-length.md). Keep the full conversion charge
of 17,192,561,420 bytes, 13 GiB for widening, 512 KiB per padded
slot and 384 MiB of allocator cache. Reserve **3,584 bytes per pixel**
instead of 4,096. The maximum solo plan falls from 49.387 to
47.387 GiB. The default budget remains 48 GiB.

The transformer and decoder do not coexist. The full conversion and
fixed term cover buffered widening. Denoising growth measured about
1 KiB per pixel. At QHD and 2048² the high-water mark shifts to the
last upsampling convolution. For this stage, check the entire observed
footprint, including decoder weights. Never deduct a released transformer
from the decoder peak. Reserve enough to cover 2 GiB plus 10 KiB per
pixel for that stage alone. At the area cap this requires 42 GiB.
The conversion, fixed and image charges already total 43.012 GiB there,
even before text and cache. The gap increases at smaller areas. The
area rate is the smallest half-KiB increment satisfying this bound.
This relies on the existing stage lifetimes. Requalify before raising
the cap or changing evaluation order, precision or kernel selection.

Discovery checks aligned squares up to the smaller of the side limit
and the integer square root of the area cap. It reserves the maximum
prompt. A job uses its actual padded length. The daemon checks the
budget and other residency again at dispatch. Smaller configured
budgets can admit a short request and refuse a longer one at the same
size. Neither input is resized or truncated.
