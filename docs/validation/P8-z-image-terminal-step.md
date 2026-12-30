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

## GPU results pending

Run the reference parity test and compare images, time and peak memory
against the baseline. Verify eight timed evaluations and completed
denoising progress of eight out of eight for a default request. GPU
parity, image comparisons, timing and memory have no results yet.
