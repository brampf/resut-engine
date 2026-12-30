# P8 Z-Image-Turbo terminal step

The last two sigmas are zero. With finite velocity, the last Euler
update adds zero to the FP32 sample. The Engine skips that evaluation.
The default schedule reports nine steps and runs eight evaluations.
The two-step schedule runs one evaluation. Progress and timing count
only the work that runs.

The OPT-002 classification is **numerically preserving**. The CPU test
checks the sigma intervals and verifies bit-identical samples for finite
test inputs at 2, 9 and 50 steps. Adding zero can change the sign of a
negative zero. The decoder shift maps both signs of zero to the same
value. The reference captures keep all nine evaluations.
The trajectory test checks the first eight as before and
compares the final sample with `scheduler_08` under its frozen limit.
The standalone teacher-forced checks still cover every captured stage.

Formatting and both locked all-target Clippy sets passed. The headless
workspace suites passed 157 tests with defaults and 155 without
defaults. Both ignored 35 opt-ins and had zero failures. Ruby syntax
and six synthetic Q4 metrics cases passed.

## GPU results

Measured on 2026-12-30 on the reference Mac against the 0.5.0 build,
with seed 42 and BF16. Each build served two sessions in the order
0.5.0, candidate, candidate, 0.5.0.

| Request | 0.5.0 job s | Candidate job s | Evaluations | PNG |
| --- | ---: | ---: | ---: | --- |
| 1024×1024, first job | 34.89, 31.36 | 29.81, 29.09 | 9 → 8 | Identical |
| 1024×1024, second job | 30.33, 29.06 | 28.39, 27.09 | 9 → 8 | Identical |
| 1920×1088 | 65.75 | 57.97 | 9 → 8 | Identical |
| 512×512, 4 steps | 3.55 | 3.00 | 4 → 3 | Identical |

The 512×512 request with two steps completed with one evaluation.
MLX peaks were unchanged at 23.307 GiB for 1024×1024 and 27.715 GiB for
1920×1088. Other processes were active, and there are only two values
per 1024×1024 case, so the times show the direction and approximate
size of the gain. They are not a benchmark result.

`g3a_reference_acceptance` passed for pear, boat and pitcher under the
unchanged frozen limits, including the final sample against
`scheduler_08`. The progress total of eight was reviewed in code and was
not observed through a client.
