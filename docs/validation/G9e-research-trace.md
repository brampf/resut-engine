# G9e — Complete Research traces

G9e addresses the capacity-128 stop in [G9b](G9b-restart.md#loss-checks-and-research-stop).
The [frozen budgets](G9b-budgets.md) and numerical tolerances apply unchanged.
The folding and loss accounting are specified in [ADR 0017](../adr/0017-observability-builds.md#g9e-repeated-denoising-observations).

## Capacity

Both models allow up to 50 steps. Klein starts at one and Z-Image at two.
The table gives peak trace entry counts for successful jobs with all of each
row's collectors on. It assumes a cold load with eviction, all standalone
tensor statistics available, and mixed sample availability per folded
operation. The latter costs one more entry than a fully measurable range.
`N` is the requested step count.

| Collectors | Klein entries / maximum | Z-Image entries / maximum | Guaranteed zero drops at capacity 128 |
| --- | --- | --- | --- |
| Minimal | 0 / 0 | 0 / 0 | Both models through 50 |
| Standard | 10 + N / 60 | 10 + N / 60 | Both models through 50 |
| Observable or Research with diagnostics off | 19 + 3N / 169 | 20 + 5N / 270 | Klein through 36, Z-Image through 21 |
| Research with diagnostics on | 66 + N / 116 | 96 + N / 146 | Klein through 50, Z-Image through 32 |

The Research formula is 65 entries for Klein at one step, where mixed
availability cannot occur. Above the guaranteed limits, retention still
depends on actual residency, collector switches and sample availability.
The 50-step worst case for Z-Image can require 18 more entries than the cap.
The loss counter is in original observations, so it can exceed the number
of missing entries. The fixed Standard counters (up to 14) and two collector
counters sit outside the capped list.

Standard has at most ten fixed trace entries and one duration per completed
denoising step. Profiling adds five dispatch entries, one model residence
span, and three unnumbered pipeline spans on Klein or four on Z-Image.
Without diagnostics it adds two spans per Klein step and four per Z-Image
step. With diagnostics, the per-step spans are folded with the corresponding
tensor observations. Klein has three standalone tensors of ranks 3, 4 and 4,
and two rank-3 denoising ranges. Z-Image has four standalone tensors of ranks
2, 4, 4 and 4, and four denoising ranges of ranks 4, 1, 4 and 4. Each standalone
tensor uses at most its rank plus five entries. Each range uses at most its
rank plus seven entries, including the total host span and mixed availability
count. The shapes and dtypes stay stable within each operation for the
supported BF16, 8-bit and 4-bit serving paths.
