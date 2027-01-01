# 0035 Full models only

Decided by the owner on 2026-12-29.

The Engine serves the published full models. It no longer creates or runs 8-bit and 4-bit versions.
They saved memory but drew different pictures. Macs with little memory lose an option: FLUX.2
klein at 512 × 512 once needed 9.75 GiB in full and 6.21 GiB in 8-bit.

- Requests for `u8` or `u4` are refused, never replaced by another precision.
- Old private versions are listed with the state `error` and use no memory. `model remove
  --precision u8` or `u4` deletes them.
- The values `u8`, `u4` and `optimized` stay in the revision 1 formats, so older results stay readable.
- The packed limits in [tolerances.toml](../validation/tolerances.toml) are retired.
