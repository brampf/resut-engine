# 0037 Read staged weights directly into MLX buffers

P7, RUN-004/005/007. Supersedes the staged loading mode in
[0027](0027-flux3-inference.md), [0031](0031-hugging-face-cache.md) and
[0033](0033-qwen-image-inference.md) for Qwen-Image-2.1, Turbo and FLUX 3.
Apply the decision to both pinned Hugging Face snapshots and private
Engine conversions. [P7 measurements and review](../validation/P7-repeat-jobs.md).

Read each active tensor in source offset order, in positional reads of
up to 8 MiB into its final MLX-owned allocation. The Metal allocator
provides shared storage. This uses one userspace payload allocation per
tensor. The OS may separately cache the source pages. Release the stage
through the existing evaluated boundary. Turbo still widens its BF16
decoder coefficients, and FLUX 3 still widens its BF16 text and
transformer coefficients one tensor at a time. The pipeline handle keeps
verified inputs and tokenizer state across jobs. Each job loads its own
learned weights. FLUX.2 Klein retains its existing mapped BF16 text path
and Z-Image retains its existing buffered conversion.

Keep the Hub verification and clone-isolation rules in ADR 0031. Without
a clone, check the verified descriptor identity after each complete tensor
read. For a private conversion, bind the open descriptor to its identity
before parsing the header and check it after parsing and after each tensor
read. Validate dtype, shape and bounds before allocation. Retry interrupted
reads. A change in the descriptor identity, an unexpected end of file or
an I/O failure discards the incomplete stage. The array becomes available
to the adapter only when its whole buffer has been filled and checked.
Poll the existing cancellation and pressure checkpoint between tensors,
including when FLUX 3 loads its decoder.

Keep the existing admission charge, budgets and cache bound. The Qwen
weight charge is 30,379,334,224 bytes. Its larger BF16 stage is
15,136,802,816 bytes, about 14.10 GiB. Direct reads do not need a tensor-sized
staging allocation or an 8 MiB userspace read buffer. The existing
1,245,708,288-byte loading allowance remains reserved and covers header
and tensor metadata. The Turbo widening allowance still covers its
506,140,968 BF16 decoder bytes alongside the charged FP32 decoder.

FLUX 3 charges 17,192,461,452 bytes of storage weights plus the existing
13 GiB fixed allowance, or 31,151,105,164 bytes before the image, text and
allocator-cache allowances. Even a full BF16 transformer plus its FP32
copy would occupy 29,269,484,544 bytes. The actual widening releases the
raw tensor as soon as its copy has been evaluated. The same stage
accounting continues to cover native FP32 decode after denoising.

During the stage, the direct allocation uses dirty memory where a mapping
used clean, reclaimable file pages. Claude measured a Qwen Turbo process
peak up to 14.6 G at 640² for direct reads, versus 2.6 G for mapping.
These are `vmmap` footprint readings and exclude much of the clean
mapped data. The charge still uses the full weights, and the same
admission and pressure rules apply on smaller Macs. For example, the
default 24 GiB budget on a 32 GiB Mac is below the Qwen weight charge and
the FLUX 3 solo estimate. On a Mac where a request fits, the dirty stage
allocation leaves less headroom for concurrent applications and its
pages can require compression or swap. Retain the existing bounded
allocator cache and pressure purge. A single exploratory success-path
purge run did not establish a repeatable benefit.
