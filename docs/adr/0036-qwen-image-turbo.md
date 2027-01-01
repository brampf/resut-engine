# 0036 Qwen-Image-2.1 Turbo is the recommended Qwen model

Requirement MOD-010. Decided by the owner on 2026-12-29.

The original model needs 40 steps and was too slow in use. The publisher's Turbo model needs 8.
Turbo is listed first, and the original stays available as its own model.

Both use the same code. Each has its own pinned files, schedule, license link and accuracy limits. Turbo's
decoder is published in BF16 and widened to FP32 when loading.
[What differs](../specs/qwen-image-2.1-turbo.md)
