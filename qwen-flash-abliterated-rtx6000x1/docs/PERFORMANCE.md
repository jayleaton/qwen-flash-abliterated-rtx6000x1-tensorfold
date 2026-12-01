# Performance (ported, measured on the old pin)

Every number here is ported from an earlier, unpublished one-GPU NVFP4 recipe's session and is
**measured on the old pin**: engine `924d50a9d` plus its 15-patch series (tree `3236c674a`), release binary
`15f909a78`, weights the control pack at `fc694b54`, one RTX PRO 6000 Blackwell. None of it is this
recipe's pin (`1a3a10d9` plus its series) or the shipped abliterated weights: this recipe's own numbers are in the
repository [README](../../README.md) and [RUNBOOK](../../RUNBOOK.md).

## One GPU (the `default` profile's source, old `tp1`)

Cold rows: one cold prompt each at a 139,264-token window, `--prompt-cache-gib 0`. Decode: N streams of the
code or chat prompt, 256 greedy tokens each, aggregate tok/s. Each figure is one run; A-vs-A noise was at
most 1.5%.

| arm | cold 8K | cold 32K | cold 128K | codex1 | codex4 | codex8 | codex16 | chatx1 | chatx4 | chatx8 | chatx16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| one GPU | 8,818 | 8,963 | 8,528 | 291 | 923 | 1,453 | 1,607 | 200 | 663 | 1,045 | 1,311 |
| codex32 | does not fit (see [CAPACITY](CAPACITY.md)) | | | | | | | | | | |

## Token hashes (the reference this pin reproduces)

sha256 of the token ids: cold 8K `fa345c10f631`, 32K `b59d8e0ea7d8`, 128K `974fa8bcd14d`; decode code
`4e759dbd859c`, chat `764da77fbd3f` (full values in `gates/control.hashes.json`). The decode hashes matched
an earlier RTX PRO 6000 host's, and every concurrent reply equalled its alone and serial runs.

## Where a decode round's time goes (old pin, nsys)

| profile | compute only | idle (host, launch, sync) | compute ms a round |
| --- | --- | --- | --- |
| one GPU, 1 stream | 84% | 16% | 43.2 |
| one GPU, 16 streams | 85% | 15% | 105.1 |

A one-GPU round is compute-bound with no collectives: graphs and transport levers cannot pay here; the
levers that act are the prompt chunk, the draft chain and the batched lanes.

## Hardware (the old session's host)

Two RTX PRO 6000 Blackwell Workstation Edition cards, 600 W, SM clock up to 3,090 MHz (sustained about
2,830 MHz at about 418 W, no throttling), driver 595.112.07, AMD EPYC 9575F, Linux 6.8 in a container.
Memory 1.46 TB/s achieved; host to device 57 GB/s; dense BF16 557 / FP8 1,100 TFLOPS. Same-host ABBA only:
numbers from one host do not predict another's.

## One shard a rank

`patches/tpx` is the first step toward any `--tp`: the engine cuts one shard a rank at load (its attention query and
KV heads, its DeltaNet value heads and the key head each reads, its routed experts, whether it adds a layer's shared
expert, and its head's vocabulary columns), and every family's load and launches read it. On one GPU the shard is the
whole model, so every launch and its arguments are what they were; two ranks keep their cuts, which the host tests
show are the shard's ranges, and three ranks are partitioned (KV heads {0}, {0,1} and {1}; 16 value heads each with
key heads 5 and 10 on two ranks; 171, 171 and 170 experts; 82,816 vocabulary columns each) but not yet served.

The series changes no decode code, but its load code changed size and moved the decode code linked after it: with the
same 714,150 kernels, grids and GPU time (nsys), `moe-fp4` decoded at x0.997 on one base and x0.989 on the next. So
the load functions it changes (`initRank`, `loadLayerAtRank`, `loadOwn`, the MTP `Head.init`) and the whole-model
shard link into `tf_load`, a section after `.fini`; each leaves its base footprint of int3 in `.text`, and `tf_load` is
padded to whole pages (`cuda_load_place.zig`). Against the base build, `.text` has the same address, size and
instructions, every function its base address, and `.plt` and the data move by 0x21000, whole pages. A hold is the base
function's distance to the next one; after a rebase a build with marker holds measures them again.

Measured on one RTX PRO 6000 (GPU 1) against the build without it, 16 single-stream prompts at 256 tokens, best rep
a prompt: `fast` x1.002 (95% 1.001-1.003); `moe-fp4` x0.998 (95% 0.998-0.999) in one A B B A and x1.005 (95%
1.004-1.006, 0/16 prompts lower) in the next. That first run's two A arms differed by 0.9%, so both moe-fp4 results are
within run drift. `default`, `moe-fp4` and `fast` keep their 12/12 hashes and pass nondeterminism.

## N-rank all-reduce

`patches/tpx` 0003 adds the collectives a sharded rank needs, and one GPU never calls them. Each rank reports its
host boot id and device UUID over a star of control links (rank 0 takes the others in rank order), and every rank
agrees on one world table. NCCL serves the world when every device is distinct. Peer buffers serve it when every
rank is on one host. A BF16 all-reduce at or below 256 KiB (51 rows of 2,560) goes to the peers, and so does any
size NCCL cannot serve (two ranks on one device). Larger sums go to NCCL.

Both paths sum in fixed rank order: FP32 from rank 0 up, rounded once to BF16, so every rank gets the same bits on
every run. The peer path is one kernel that a CUDA graph captures. Each block pushes its part of the sum into every
peer's IPC-mapped buffer and waits on per-block release/acquire flags; the epoch lives on the device. The NCCL path
sends each rank its share of every rank's terms, sums the shares in rank order, then gathers them in place, so its
traffic is a ring's at any N.

`tf-cuda-test tpx-allreduce RANK WORLD PORT` is the device contract. It checks rows 1, 2, 3, 4, 5, 8, 13, 16, 51,
52, 1,024 and 8,192 of 2,560 against a host rank-order reference, with signed zeros and cancelling terms, over 5
runs each. It replays a captured 16-row sum 100 times with new terms. Every check passes on both GPUs of one box
(2x RTX PRO 6000, PCIe, `NODE` in `nvidia-smi topo`), and with every rank on one GPU:

| world, GPUs | paths checked | sums at 12 widths | 5 runs | graph, 100 replays |
| --- | --- | --- | --- | --- |
| N=2 on GPUs 0, 1 | auto, peers, NCCL rank order, plain `ncclAllReduce` | all equal the reference | bit-identical | exact |
| N=3 on GPUs 0, 1, 1 | auto, peers | all equal the reference | bit-identical | exact |
| N=2 and N=3 on GPU 1 | auto, peers | all equal the reference | bit-identical | exact |

Two ranks on one device are not distinct to NCCL (it refuses a repeated GPU), so a world with a shared device takes
the peer path at every size. The NCCL rank-order path at N=3 needs three GPUs; its calls at N=2 to 4 are host tests.

N=2 over GPUs 0 and 1, rank 0, microseconds a sum (bus bandwidth equals algorithm bandwidth at two ranks):

| rows of 2,560 | bytes | peers | peers, graph | NCCL rank order | plain `ncclAllReduce` |
| --- | --- | --- | --- | --- | --- |
| 1 | 5,120 | 6.2 | 4.5 | 349 | 190 |
| 16 | 81,920 | 7.5 | 6.3 | 338 | 198 |
| 51 | 261,120 | 13.1 (19.9 GB/s) | 11.5 (22.8 GB/s) | | |
| 1,024 | 5,242,880 | 250 (21.0 GB/s) | | 353 (14.9 GB/s) | 383 (13.7 GB/s) |
| 8,192 | 41,943,040 | 1,998 (21.0 GB/s) | | 1,147 (36.6 GB/s) | 1,577 (26.6 GB/s) |

The NCCL times include the host's wait on each group, which a graph would not have. The peer path is faster up to
at least 1,024 rows, so the 256 KiB switch is conservative and can move once a served pass measures it.

The same-device runs below show the scheduler's time slice, not the kernel's (ranks on one device are time-sliced
without MPS); they check correctness only. N=3 on GPUs 0, 1, 1 reads like N=2 on one device (2,192 us at 1 row),
since two of its ranks share GPU 1.

| world, GPUs | 1 row | 16 rows | 51 rows |
| --- | --- | --- | --- |
| N=2 on GPU 1 | 2,188 us | 2,198 us | 2,209 us |
| N=3 on GPU 1 | 4,385 us | 4,400 us | 4,435 us |
| N=3 on GPUs 0, 1, 1 | 2,192 us | 2,199 us | 2,213 us |

At one GPU the series links the changed load functions into `tf_load` as before (`load_place.zig`, now under
`cuda/`), and the peer kernel image into `tf_images` after `.data`. Against the M1 build, `.rodata`, `.eh_frame` and
`.text` keep their addresses and sizes, and every function outside the holds keeps its address and instructions.
`default`, `moe-fp4` and `fast` keep their 12/12 hashes and pass nondeterminism. Against the M1 build, best tok/s of
16 prompts, A B B A:

| profile | first round | confirm round |
| --- | --- | --- |
| `fast` | x1.000 (95% 0.996-1.003) | x0.996 (95% 0.991-1.001) |
| `moe-fp4` | x0.999 (95% 0.998-1.000) | x0.998 (95% 0.996-1.000) |

Every interval reaches 1.000. Other jobs shared the box in all four rounds. The `fast` confirm's second B cell read
cold 8K at 3,272 and 4,298 on two repeats, and the `moe-fp4` confirm's x12 mixed fell to 478 on a B cell and 498 on
an A cell (about 653 otherwise).
