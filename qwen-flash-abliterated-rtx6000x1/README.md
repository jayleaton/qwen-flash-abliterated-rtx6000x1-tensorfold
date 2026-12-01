# Qwen3.8 Flash Next, abliterated NVFP4, on 1x RTX PRO 6000 or 1x DGX Spark with TensorFold

One `recipe.toml` plus what is the model's own: its weights' checksums, its gate tables, its profiles and the
arms that measure its levers. The kit this repository hosts runs the rest (`recipe fetch`, `prepare`, `serve`,
`gate`, `bench`, `soak`); start from the repository [README](../README.md) for the results and the quick start.

## What it serves

- **Shipped weights:** [`dealignai/Qwen3.8-Flash-Next-ABLITERATED-NVFP4`](https://huggingface.co/dealignai/Qwen3.8-Flash-Next-ABLITERATED-NVFP4)
  at `be794b990578ef3031eccf9f28e675a289a09ee9` (ModelOpt NVFP4, 208 LFS files; `config/weights.sha256` and
  `config/weights.blob` hold the Hub's hash of each). The pack states its quantization as `quant_algo: NVFP4`
  with an ignore list (not the control pack's `MIXED_PRECISION` per-layer rows) and stores its MTP experts
  fused in BF16; the `patches/loader` series reads both, host-quantizing the fused experts into the FP8 form
  the head already serves.
- **Control weights:** [`nvidia/Qwen3.8-Flash-Next-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4)
  at `fc694b54fb0174e0913e6adf86691ef85a4ead47` (`config/control.*`), the pack the earlier one-GPU reference
  measured. This pin reproduces that reference's token hashes on it exactly (`gates/control.hashes.json`); the
  kit holds one weight set, so the control pack is this recipe's own recorded addition.

## Where it came from

The `default` profile is the one-GPU profile of an earlier, unpublished NVFP4 recipe for this card, rendered to
the same serve arguments. That recipe's measured rows are kept in [docs/PERFORMANCE.md](docs/PERFORMANCE.md) and
[docs/CAPACITY.md](docs/CAPACITY.md) with a *measured on the old pin* label; this recipe's own numbers are in the
repository [README](../README.md) and [RUNBOOK](../RUNBOOK.md), and what is still open in
[docs/KNOWN-ISSUES.md](docs/KNOWN-ISSUES.md).

## Profiles

| profile | serves | note |
| --- | --- | --- |
| `default` | one GPU, `--context 16384 --parallel 16`, `KEPT=device` | the shipped profile: every lane off, gated and soaked, and the reproduction reference; `KEPT=device` pins main's memory layout for that check |
| `optimised` | `--parallel 12`: `GDN_SPLIT`, `CHUNK_SOLO` 8192, `ATTN_LANES`, `ROLL_BATCH`, `ROUTE_FUSED`, `READOUT_DECODE`, `MOE_RT4`, `KEPT=host` | every one-GPU lever: cold 8K +4.6%, x12 +8% code and +12% chat over `default`, one stream flat; not soaked yet |
| `agent` | `optimised` less `CHUNK_SOLO` at `--context 262144 --parallel 8`, every stream on one shared K/V page pool, prompt cache 32 GiB in host RAM and on disk ([below](#prompt-states-on-nvme)) | the coding-agent window, where agents stop compacting and mis-quoting `edit` text: short chats cost little, one session can grow to 262,144 tokens; gated and soaked on a GB10 and on a 6000 (RUNBOOK G2-G9) |
| `fast` | `optimised` plus `HC_SLOT16`, `GDN_WY`, `QSA_TC` | opt-in, not shipped: the prefill levers that change long-prompt tokens, each with default's eval; cold 8K about +7% over `optimised` on a GB10, +2.3% on a 6000 ([below](#the-fast-profile)) |
| `moe-fp4` | `fast` plus `--precision checkpoint`, `MOE_FP4` | opt-in, not shipped: SM120/SM121 TMA warp-specialized and W-resident FP4xFP4 routed MoE stacked with `fast` (all its levers, `QSA_TC` included); cold 8K 2,760 tok/s on a GB10 ([below](#the-moe-fp4-profile)) |
| `w4a4` | `optimised` plus `--precision checkpoint` | opt-in, not shipped: the routed experts in the pack's own NVFP4 x NVFP4 math; other tokens, its own hash rows; measured on a GB10 only ([below](#the-w4a4-profile)) |

## Levers and switches

The `optimised` stack as a whole is measured on one 6000 against `default` (the RUNBOOK's R3 row), with the same
tokens: the bench holds every cell to the recorded token hash, and `agent`, which carries every lever but
`CHUNK_SOLO`, passes the hash gate. Each lever's own share is not measured: the numbers below come from earlier
recipes' sessions on other pins and cards. The [switch policy](../docs/switch-policy.md) lets a served profile set
only product rows, so each carries its evidence in its reason; a leave-one-out ABBA at the 3% bar would decide each
lever alone.

| switch | on | expected from | measured alone at TP1? |
| --- | --- | --- | --- |
| `TF_FLASHNEXT_GDN_SPLIT` | `optimised` | **measured** +9.7% cold 32K on one 6000 on the old pin, exact ([PERFORMANCE](docs/PERFORMANCE.md)) | not on this pin |
| `TF_FLASHNEXT_CHUNK_SOLO=8192` | `optimised` | +15-23% solo prefill on a 6000-class card | no |
| `TF_FLASHNEXT_ATTN_LANES` | `optimised` | +2.5% one card elsewhere, +1.3-1.6% at x8/x16 | no |
| `TF_FLASHNEXT_ROLL_BATCH` | `optimised` | part of a measured +4.3% decode stack, alone within noise | no |
| `TF_FLASHNEXT_ROUTE_FUSED` | `optimised` | the NVFP4 plan path never ran on a GPU | no |
| `TF_FLASHNEXT_READOUT_DECODE` | `optimised` | small decode gain elsewhere | no |
| `TF_FLASHNEXT_MOE_RT4` | `optimised` | **measured** on one GB10 (`patches/moe-rt4`): the same tokens, 12 decode hashes and the cold 8K and 32K rows; cold 8K +1.4%, 32K +1.4% between two `optimised` arms within 0.1% | on a GB10; not on a 6000 |
| `TF_FLASHNEXT_HC_SLOT16` | `fast` | **measured** on one GB10 (`patches/hc-slot16`): cold 8K +4.6%, 32K +4.1% over `optimised`; on one 6000 +1.8%, +1.7%; other long-prompt tokens, default's eval ([below](#the-fast-profile)) | on a GB10 and a 6000 |
| `TF_FLASHNEXT_GDN_WY` | `fast` | **measured** on one GB10 (`patches/gdn-wy`): cold 8K +3.3%, 32K +2.5% over `fast` without it; on one 6000 its v2 form (`patches/gdn-v2`): `moe-fp4` +11.0% and +10.9%, v3 (`patches/gdn-v3`) +3.2% and +2.7% more, and v3.1 (`patches/gdn-v31`) +3.1% and +2.8% more; other long-prompt tokens, eval within the gate ([below](#gdn-v2-on-wide-parts)) | on a GB10 and a 6000 |
| `TF_FLASHNEXT_QSA_TC` | `fast`, `moe-fp4` | **measured** on one GB10 (`patches/qsa-tc`): cold 8K +1.4%, 32K +2.0% over `fast` without it; on one 6000 +0.5%, +1.6%; other long-prompt tokens, default's eval ([below](#the-fast-profile)) | on a GB10 and a 6000 |
| `TF_FLASHNEXT_MOE_FP4` | `moe-fp4` | **measured** on one GB10 (`patches/moe-fp4`): bit-exact with `w4a4` in fp32 mode; stacked with `fast`, cold 8K +9.3%, 32K +8.5% over `fast` ([below](#the-moe-fp4-profile)) | on a GB10; not on a 6000 |
| `TF_FLASHNEXT_KV_PAGES=256`, `_KV_PAGES_ALL=1` | `agent` | **measured** on one GB10: the same tokens as fixed windows, ABBA within 0.3% at the 3% bar, and on one 6000 within 1% ([CAPACITY](docs/CAPACITY.md#one-shared-kv-pool-agent)) | |
| `TF_FLASHNEXT_KEPT=host` | `optimised`, `agent` | frees VRAM for KV, restores cross PCIe; tokens should not depend on it | no |
| `TF_FLASHNEXT_KEPT=device` | `default` | main's memory layout, for the reproduction check | n/a (a placement, not a lever) |
| `TF_FLASHNEXT_DRAFTS_GREEDY=12` | the `drafts-greedy` arm | +5% greedy decode elsewhere; NVFP4 accepts fewer drafts, so it is measured alone | no |

Two pin caveats for every hash check: upstream now defaults `TF_FLASHNEXT_READOUT_FUSED` on for prompt
passes (if a hash moves, isolate with `=0` before calling it a regression), and the series keeps prompt
states in pinned host memory by default (`KEPT=host`).

**Left out on purpose:** `TF_FLASHNEXT_HIDDEN_SUM` (changes tokens; banned outright), the two-GPU lanes
(`--pp 2`, `OWNER_SLOTS`, `PEER_SLOTS`, `SPLIT_ROWS`: inert or refused at one rank), `KV_HOST` (measured
5.6-5.9x slower), fp8 KV on NVFP4 (KL 0.0328 fails the 0.02 gate), deeper drafts (14/16 -3%), and
`DRAFT_HEAD=affine4` (already this pin's default). **A follow-up, not wired:** the FP8 recipe's 0084
(`TF_FLASHNEXT_PLE_EARLY`, `TF_FLASHNEXT_ROUND_TURN`), which this series does not carry.

## Prompt states on NVMe

`agent` sets upstream's disk tier: every prompt state the RAM cache keeps is also written to a folder and read back
after an eviction from RAM or a server restart, so a long agent session is not prefilled again from its first token.
These are serve flags in `[profile.agent]`, product settings under the [switch policy](../docs/switch-policy.md):

| flag | value | what it does |
| --- | --- | --- |
| `prompt-cache-disk` | `prompt-cache` | the folder, relative to where the server starts; **point it at an NVMe**: `recipe serve ... agent ENGINE MODEL -- --prompt-cache-disk /nvme/tf-prompts` (the last value wins) |
| `spill-gib` | 128 | a state the RAM cache evicts finishes its disk write first |
| `learn-gib` | 128 | the most the store takes on disk (a 128K-token state is 3.8 GiB) |
| `learn-min-free-gib` | 32 | past this free space, states stay in RAM only |
| `learn-daily-gib` | 512 | the most it writes in a day |

Receipt (RUNBOOK S8, S9), one GB10 on its NVMe, turn-2 TTFT, the same reply tokens in every column of a row. A
session sent as one long first-turn prompt (S9, with `patches/disk`):

| session | cold | RAM hit | NVMe after restart | state on disk |
| --- | --- | --- | --- | --- |
| 64K | 32.6 s | 1.07 s | 2.73 s | 2.00 GiB |
| 128K | 67.2 s | 0.58 s | 5.07 s | 3.89 GiB |

A session grown in 16K-token turns (S8), also read back after RAM evicted it:

| session | cold | RAM hit | NVMe after eviction | NVMe after restart | state on disk |
| --- | --- | --- | --- | --- | --- |
| 32K | 15.9 s | 0.66 s | 1.92 s | 1.62 s | 1.04 GiB |
| 64K | 32.1 s | 1.38 s | 3.52 s | 2.70 s | 1.96 GiB |
| 128K | 157.1 s | 0.46 s | 5.76 s | 5.08 s | 3.82 GiB |

The engine's `patches/disk` lets one state as long as the served window reach the disk: upstream stages Flash Next's
writes under a 1 GiB permit, which skipped any prompt adding more than about 33K new tokens at once (`StagingFull`).
The permit now takes one whole state at `--context`, never past `--prompt-cache-gib`, as upstream already does for
Gemma 4; it is sized once at startup.

Hardware: the table is a GB10's (unified memory). On one 6000, where a state also crosses PCIe into the pinned host
cache (`KEPT=host`), the same sessions give the same tokens and take, cold / RAM / NVMe after eviction / NVMe after
restart: 32K 6.18 / 1.23 / 4.37 / 1.61 s, 64K 10.14 / 1.40 / 2.59 / 2.11 s, 128K 17.17 / 1.89 / 5.63 / 3.09 s; a
restore runs at about 1.85 GiB/s (RUNBOOK G6-G8, [KNOWN-ISSUES](docs/KNOWN-ISSUES.md)).
`default` and `optimised` leave the tier off: a 16K prompt prefills in about 2 s on a 6000, about what reading
its state back takes. Salted requests (`cache_salt`) stay in RAM.

## The `w4a4` profile

The pack states an input scale beside every routed expert projection's weight scales: its quantizer calibrated NVFP4
activations (W4A4), and the default path runs bf16 rows against the FP4 weights instead (W4A16). `patches/precision`
adds `--precision checkpoint`, which takes the pack's own math on Blackwell's FP4 tensor cores; `w4a4` is `optimised`
with that flag. It **changes tokens**, so it is opt-in, has its own rows in `gates/hashes.json`, and is not in
`ships`. `--precision full`, the default, runs as before: the patched GB10 binary gives all 12 recorded decode hashes
and the cold 8K hash.

Measured on one GB10 only (served `--context 65536 --parallel 4`, ABBA, a fresh server a cell, cold prompts, tok/s):

| against | cold 8K | cold 32K |
| --- | --- | --- |
| `optimised` 2,296 and 2,321 / 2,244 and 2,257 | 2,479 and 2,479: **+7.4%** | 2,401 and 2,402: **+6.7%** |
| the same flag on `default`'s 3,072-row passes, against `default` | -4.8% | -3.5% |

The gain needs the 8,192-row pass: at 3,072 rows both paths sit on reading the experts' weights, and the FP4 path is
the slower one on a GB10. A solo prompt takes the large pass; concurrent prompts share smaller ones. A 6000 has 6.6
times the bandwidth, so neither row predicts it.

Decode on the same card, `optimised` against `w4a4` (ABBA, 256 greedy tokens, aggregate tok/s): code x1 53.4 to 55.8
(+4.4%), chat x1 37.2 to 41.0 (+10.2%), code x4 168.8 to 162.6 (**-3.7%**), chat x4 120.9 to 129.1 (+6.8%). The
replies are other tokens, so the draft head's accepted count moves with them (chat 155 to 169 of 256, code 196 to
197): part of each row is the text, not the kernels. Every concurrent reply equals its alone run and every drafted
reply its plain one.

Quality against `default`, the recipe's [eval](eval/README.md) with the same flags: refusal 0/50 and over-refusal
0/30 (the same), MMLU 83.0% against 85.0% (6 questions right only for `default`, 2 only for `w4a4`, exact McNemar
p = 0.29), HumanEval 82.5% against 82.5% (the same 33 tasks). The checkpoint-math kernels pass the engine's kernel
contract on the GB10 (11 kernels, gates 1 to 4). The profile gives one answer: code `264573c23616`, chat `29fe31c8d074`,
cold 8K `f95c702eb707`, the same under `default`'s switches and `optimised`'s, and 16 copies sent together agree.

**On a 6000 it loses** (RUNBOOK W1-W7, one Server Edition at 600 W, bundle r3): the same tokens as the GB10 (`recipe
gate w4a4` 12/12, cold 8K and 32K), the same eval (0/50, 0/30, MMLU 83.0%, HumanEval 82.5%), and its `ck` kernels pass
the kernel contract on sm_120 (46 checks); but against `optimised` cold 8K is **-12.7%** (7,553 against 8,647 tok/s),
code x1 +5.6%, chat x1 +9.4%, code x12 -4.9%, chat x12 -3.4%, and on `default`'s 3,072-row passes cold 8K is -38.4%.
nsys puts the FP4 experts at 326 ms of an 8K prompt against the BF16-row path's 195. Use it on a GB10 only.

## The `fast` profile

`fast` is `optimised` plus the prefill levers whose long-prompt tokens differ from `default`'s. Each joins only after
an eval against `default` as good as `default`'s own, gated before any timing run. Short prompts keep the 12 recorded
decode hashes. It is opt-in and not in `ships`.

`TF_FLASHNEXT_HC_SLOT16` (`patches/hc-slot16`) needs `TF_FLASHNEXT_MOE_RT4`. A prompt pass's routed expert rows go to
the hyper-connection writeback rounded once to bf16, with the shared expert's rows kept in fp32, instead of eleven fp32
slots a row (top-10 routing plus the shared expert). That halves the bytes the pass writes and reads back there.
Decode passes, shared verify passes included ([`patches/hc-slot16-det`](#hc_slot16-in-shared-verify-passes)), and
every path that adds to or keeps the MoE output keep the fp32 slots. Unset, the existing kernels' SASS is unchanged on
all five served SMs.

Measured on one GB10 (served `--context 65536 --parallel 4`, ABBA, a fresh server a cell, cold prompts, tok/s):

| arm | cold 8K | cold 32K |
| --- | --- | --- |
| `optimised` | 2,348 and 2,360 | 2,290 and 2,293 |
| `optimised` + `HC_SLOT16` | 2,464 and 2,460: **+4.6%** | 2,388 and 2,385: **+4.1%** |

With the switch on, all 12 decode hashes match, 16 copies sent together agree, and the cold rows give one answer each
(8K `c9224ae8522b`, 32K `b3f8e73c2e55`). The writeback kernel passes the engine's kernel contract (7 writeback
kernels, gates 1 to 4). Quality against `default`, the recipe's [eval](eval/README.md) with the same flags: refusal
0/50, over-refusal 0/30, MMLU 85.0%, HumanEval 82.5%, all the same as `default`.

`TF_FLASHNEXT_GDN_WY` (`patches/gdn-wy`) runs a prompt pass's 36 DeltaNet layers as a chunked WY recurrence: 64-row
chunks on bf16 Tensor-Core tiles, with the convolution, gates and gated norm in the same kernel (`fn_gdn_wy`). It
reads the projection row as `fn_gdn_fused` does. Unset, its image is not loaded and the served launches are
unchanged. It runs fused only, one block a value head: on a part with at least twice as many SMs as value heads, such
as a 188-SM 6000, the switch keeps the split chain (`patches/gdn-wy` 0003). The split WY form (`fn_gdn_wy_split`)
measured 214 ms of a cold 8K pass on a 6000 against the split chain's 154 ms, and `fast` ran 5.6% slower than
`optimised` with it; the split kernels stay in the image and under the contract for a faster replacement.

Measured the same way on top of `HC_SLOT16` (the `fast` rows above, then this switch):

| arm | cold 8K | cold 32K |
| --- | --- | --- |
| `optimised` + `HC_SLOT16` | 2,393 and 2,451 | 2,339 and 2,384 |
| `fast` (+ `GDN_WY`) | 2,501 and 2,504: **+3.3%** | 2,425 and 2,415: **+2.5%** |

Its decode hashes and checks are as above, with cold rows 8K `16307318fc93`, 32K `30ae77ca5664`. Unset on the
same build, `optimised` and `optimised` + `HC_SLOT16` give their own cold rows exactly. The three WY kernels pass
the kernel contract (gates 1 to 4: within relative L2 0.03 of `fn_gdn_fused`, the split forms bit-equal to the
full one), and the eval with the `fast` flags is again the same as `default`'s: refusal 0/50, over-refusal 0/30,
MMLU 85.0%, HumanEval 82.5%.

Measured on one RTX PRO 6000 (Colab G4, 600 W; the same flags and prompts, A B B A on one build of these series and
the QSA-TC series, unset; before moe-fp4):

| arm | cold 8K | cold 32K |
| --- | --- | --- |
| `optimised` | 9,856 and 9,910 | 9,691 and 9,674 |
| `fast` | 10,065 and 10,057: **+1.8%** | 9,847 and 9,838: **+1.7%** |

On the 6000 `fast` is `HC_SLOT16` alone, and its cold rows are `HC_SLOT16`'s from the GB10 (8K `c9224ae8522b`, 32K
`b3f8e73c2e55`). The two series' 10 contract kernels (3 WY, 7 writeback) pass on sm_120, and MMLU 85.0, HumanEval
82.5 with the `fast` flags match `default`. vLLM 0.34.0 in the same session: 12,996 and 12,768.

`TF_FLASHNEXT_QSA_TC` (`patches/qsa-tc`) scores the prompt pass's QSA block indexer on bf16 Tensor-Core MMA tiles
(`fn_qsa_scores_tc`, and a paged form) in place of the scalar `fn_qsa_scores`. Its scores stay within FP32 bounds of
an FP64 sum of the relu'd head dots, and masked blocks are left unwritten, as before. Unset, its image is not loaded.

Measured on top of the rest of `fast` (A B B A, cold prompts, tok/s):

| machine | arm | cold 8K | cold 32K |
| --- | --- | --- | --- |
| GB10 | `optimised` + `HC_SLOT16` + `GDN_WY` | 2,483 and 2,486 | 2,399 and 2,412 |
| GB10 | `fast` (+ `QSA_TC`) | 2,510 and 2,528: **+1.4%** | 2,432 and 2,480: **+2.0%** |
| 6000 | `optimised` + `HC_SLOT16` + `GDN_WY` | 10,065 and 10,057 | 9,847 and 9,838 |
| 6000 | `fast` (+ `QSA_TC`) | 10,107 and 10,123: **+0.5%** | 10,006 and 9,999: **+1.6%** |

All 12 decode hashes match with the switch off and on, and the cold rows give one answer each (GB10 8K
`04e454307ef7`, 32K `031b6c4ee24c`; 6000 8K `16307318fc93`, 32K `b3f8e73c2e55`). Both QSA TC kernels pass the
kernel contract on sm_121 and sm_120 (gates 1 to 4, including exact FP32 sums at k 128 where fp16 sums would miss by
about 7,000x). Eval with the `fast` flags against `default`: refusal 0/50, over-refusal 0/30, MMLU 85.0%, HumanEval
82.5% on the GB10; MMLU 85.0, HumanEval 82.5 on the 6000. `moe-fp4` keeps it ([below](#the-moe-fp4-profile)).

`TF_FLASHNEXT_DENSE_TMA` (`patches/dense-tma`) runs SM120/SM121 warp-specialized 2D-TMA (`X`, 128B swizzle) + 1D-TMA
(`W`) BF16 dense GEMMs directly on the `qmmf` K64 packed weight layout (`128x256x64` 2-stage for `N >= 4096`,
`128x128x64` 3-stage for narrower projections, both BF16 and FP32 outputs, 0 spills on `sm_120a`/`sm_121a`). Unset,
its image is not loaded and `default` keeps its recorded 12/12 decode hashes and cold 8K hash (`16307318fc93`).

Measured on one GB10 (served `--context 65536 --parallel 4`, ABBA, a fresh server a cell, cold prompts, tok/s):

| arm | cold 8K | cold 32K |
| --- | --- | --- |
| `moe-fp4` (`DENSE_TMA` off) | 2,750.7 and 2,749.3 | 2,694.0 and 2,691.0 |
| `moe-fp4` + `DENSE_TMA` | 2,860.8 and 2,856.9: **+4.0%** | 2,799.3 and 2,722.3: **+2.5%** |
| `fast` + `DENSE_TMA` | 2,606.5 (**+3.4%** vs `fast`) | 2,557.2 (**+3.3%** vs `fast`) |

On GB10 `nsys` (8K cold pass), `tf_dense_tma_256_bf16` (380.1 ms) and `tf_dense_tma_128_f32` (186.4 ms) replace
`qmmf_prompt_k32` + `qmmf_128x128(f32)` + `tf_qmmf_shared64` (675.4 ms -> 566.5 ms, **-108.9 ms/pass**). All 4
`dense_tma` kernels pass the engine's kernel contract (4/4 gates 1 to 4 including odd `ldy`, 2/2 planted controls red,
4/4 live register/shared-memory limits exact; all 6 `qmmf prompt` kernels pass unchanged). All 12 decode hashes match
(`*` on `fast`, `w4a4` on `moe-fp4`), 16 concurrent copies agree, and cold rows give one answer each (`moe-fp4`: 8K
`b9a906d69b0a`, 32K `b3f8e73c2e55`; `fast`: 8K `846779b52ee2`, 32K `30ae77ca5664`). Eval on the combined
`moe-fp4 + DENSE_TMA` stack against `default`: refusal 0/50, over-refusal 0/30, MMLU 84.5% (-0.5), HumanEval 80.0%
(-2.5). Not yet measured on a 6000.

`TF_FLASHNEXT_ATTN_SPLITKV` (`patches/attn-splitkv`) replaces `fn_attn_fused` (contiguous and paged) with a 4-warp
split-KV kernel (`fn_attn_splitkv`, `fn_attn_splitkv_paged`, 40 KiB shared memory, 2 CTAs/SM, 0 spills across all five
served SMs) where each warp streams its own 16-key tiles with zero block syncs inside the KV loop, keeps softmax
weights `P` directly in `m16n8k16` MMA registers without shared-memory round-trips, uses `ex2.approx.ftz.f32`, and
merges partial outputs once at the end in fixed warp order. Unset, its image is not loaded and `default` keeps its
recorded 12/12 decode hashes and cold 8K hash (`16307318fc93`).

Measured on one GB10 (served `--context 65536 --parallel 4`, ABBA, a fresh server a cell, cold prompts, tok/s):

| arm | cold 8K | cold 32K |
| --- | --- | --- |
| `moe-fp4` (`ATTN_SPLITKV` off) | 2,752.0 and 2,742.8 | 2,690.1 and 2,683.4 |
| `moe-fp4` + `ATTN_SPLITKV` | 2,886.4 and 2,884.5: **+5.0%** | 2,846.6 and 2,837.7: **+5.8%** |
| `fast` + `ATTN_SPLITKV` | 2,623.7 (**+4.1%** vs `fast`) | 2,589.3 (**+4.6%** vs `fast`) |

On GB10 `nsys` (8K cold pass), `fn_attn_splitkv` runs in **230.5 ms/pass** against `fn_attn_fused`'s 374.1 ms/pass
(**-143.6 ms/pass, -38.4%**). Both contiguous and paged kernels pass the engine's kernel contract (2/2 gates 1 to 4,
worst 0.000 of the `attention_ref` bound, exact non-finite bytes vs float64, exact FP32 sums at k 2048, live register
and shared-memory limits exact). All 12 decode hashes match (`*` on `fast`, `w4a4` on `moe-fp4`), 16 concurrent copies
agree, and cold rows give one answer each (`moe-fp4`: 8K `404f41171d10`, 32K `f3a1557729c2`; `fast`: 8K
`da812e06023f`, 32K `e04a5c12ac0d`). Eval on `moe-fp4 + ATTN_SPLITKV` against `default`: refusal 0/50, over-refusal
0/30, MMLU 84.0% (-1.0), HumanEval 80.0% (-2.5). Not yet measured on a 6000.

## GDN v2 on wide parts

`patches/gdn-v2` gives `TF_FLASHNEXT_GDN_WY` a form for parts with an SM for every two value heads (a 188-SM 6000;
full heads only). The pass runs `fn_gdn_front`, then `fn_gdn_wy_prep` (each chunk's WY inverse T, decays and betas),
`fn_gdn_wy_loc` (every tile that does not depend on the state, a block a chunk and value head: W, q, k, U and the
masked q k^T, all in parallel) and `fn_gdn_wy_rec2` (192 blocks, only the four state products a chunk, the next
chunk's tiles prefetched), then `fn_gdn_norm_bf16`. The tiles (about 0.5 GB at 8K) live in the MoE slots, which are
free between the layer's writeback and its experts; without them, or with keep hooks, the pass takes the split chain
as before. A GB10 (48 SMs) keeps fused WY: there v2 is slower (273 GB/s cannot carry the tiles), and `moe-fp4`'s
cold rows are the same with and without the series (8K `2680c5221304`, 32K `36c63697e890`, 12/12 decode hashes; A B
B A on main's stack, cold 8K 3,116.8 and 3,086.9 without, 3,114.7 and 3,112.9 with).

Kernel timings on one 6000 (8K, ms a layer): front 0.457, prep 0.365, loc 0.698, rec2 0.741, norm 0.186 = 2.447, or
88 ms over 36 layers against the split chain's 154. Measured on one RTX PRO 6000 (Colab G4, 600 W, served
`--context 65536 --parallel 4`, A B B A, a fresh server a cell, cold prompts, tok/s), main without and with
`patches/gdn-v2` (the same tree, `fa65cdd` and `4246e4a`):

| arm | cold 8K | cold 32K |
| --- | --- | --- |
| `moe-fp4` | 12,721.2 and 12,745.2 | 12,637.3 and 12,616.3 |
| `moe-fp4` + v2 | 14,115.0 and 14,158.0: **+11.0%** | 13,996.9 and 14,014.4: **+10.9%** |
| `fast` | 10,974.1 and 10,907.8 | 10,855.4 and 10,848.8 |
| `fast` + v2 | 12,003.3 and 11,984.4: **+9.6%** | 11,871.0 and 11,875.6: **+9.4%** |
| vLLM 0.34.0 | 13,008.1 | 12,816.7 |

With v2, `moe-fp4` is ahead of vLLM in the same session by 8.7% (8K) and 9.3% (32K). Unset, `optimised` gives the
same cold rows on both builds (8K `16307318fc93`, 32K `15ff5ab0b668`); with v2, cold rows give one answer each
(`moe-fp4` 8K `b9a906d69b0a`, 32K `37cb0b8aab93`; `fast` 8K `2680c5221304`, 32K `02ea9acd4951`). The four WY kernels
and v2 pass the kernel contract on sm_121 and sm_120 (v2 within relative L2 0.03 of `fn_gdn_fused` on out, state and
marks, five runs byte-identical), and the three new kernels' register records match nvcc on all five SMs. Eval gate
on the 6000 against `default`: `moe-fp4` MMLU 83.0 (-2.0), HumanEval 82.5 (+0.0); `fast` MMLU 84.0 (-1.0),
HumanEval 82.5 (+0.0).

## GDN v3 on wide parts

`patches/gdn-v3` replaces the v2 form with three kernels:

- `fn_gdn_wy_front`: `fn_gdn_front`'s conv and q, k norms, 32 rows a block, written bf16. It is bit for bit what pl3
  reads, so it changes no token on its own.
- `fn_gdn_wy_pl3`: one block a chunk and key head. k k^T and q k^T are computed once for the key head's three value
  heads, then T, W, U and P for each of them; raw q and k are stored once a key head.
- `fn_gdn_wy_rec3`: the state products on BV 64, with the q and k decays applied as row scales and the gated norm
  fused over a 2-CTA cluster.

The workspace drops from 514 MB to 317 MB at 8K. A GB10 keeps fused WY: `moe-fp4`'s cold rows and 12 decode hashes
are the same as main's (8K `2680c5221304`, 32K `36c63697e890`).

Measured on one RTX PRO 6000 (Colab G4, 600 W, served `--context 65536 --parallel 4`, A B B A, a fresh server a cell,
cold prompts, tok/s), main (with `patches/gdn-v2`) against main with `patches/gdn-v3`:

| arm | cold 8K | cold 32K |
| --- | --- | --- |
| `moe-fp4` | 14,027.6 and 14,140.8 | 14,021.8 and 13,987.2 |
| `moe-fp4` + v3 | 14,522.2 and 14,550.3: **+3.2%** | 14,384.4 and 14,392.0: **+2.7%** |
| `fast` | 11,980.3 and 11,993.9 | 11,863.8 and 11,878.1 |
| `fast` + v3 | 12,259.5 and 12,237.7: **+2.2%** | 12,137.4 and 12,133.2: **+2.2%** |
| vLLM 0.34.0 | 13,077.9 | 12,817.5 |

With v3, `moe-fp4` is ahead of vLLM in the same session by 11.2% (8K) and 12.3% (32K). nsys of one cold 8K pass:
GDN 87.3 ms with v2 and 70.9 ms with v3 (rec3 37.1, pl3 20.5, front 13.3); the kernel sum is 533.8 and 517.2 ms.
Unset, `optimised` gives the same cold rows on both builds (8K `16307318fc93`, 32K `15ff5ab0b668`); with v3, cold
rows give one answer each (`moe-fp4` 8K `404f41171d10`, 32K `d36c1d36ea91`). The WY contract passes on sm_121 and
sm_120 (v3 within relative L2 0.03 of `fn_gdn_fused`, five runs byte-identical); the three new kernels' register
records match nvcc on all five SMs. Eval gate on the 6000 against `default`: `moe-fp4` MMLU 83.5 (-1.5), HumanEval
80.0 (-2.5); `fast` MMLU 85.0 (+0.0), HumanEval 82.5 (+0.0).

## Prompt-cache parity

A soak of `moe-fp4` with the 8 GiB prompt cache on found that a resumed prompt did not always give the fresh prompt's
tokens. The bounded levers ran only above row thresholds (`DENSE_TMA` from 512 rows, `MOE_FP4` and `HC_SLOT16` from
128, `ATTN_SPLITKV` above 256, `GDN_WY` from 64 or at a mark), so a resumed pass, which is shorter, cut the same rows
onto other kernels. `patches/parity` makes a row's bits independent of the pass that holds it:

- every bounded lever runs on every prompt pass at any row count and never in a decode or verify window;
- with `GDN_WY` the prompt cache marks and resumes on a 64-row grid, the WY chunk grid, and a repeated prompt keeps
  a state at that grid's last start (an 8K repeat resumes at 8128);
- the hyper-connection read-out's down projection stays off `DENSE_TMA`: the read-out takes fused tiles from 768
  rows and decode tiles for a few rows, which keep the native lane's bits, and `DENSE_TMA`'s do not.

The check: 7 three-turn greedy chats (odd ones behind a 4.3K-token prefix) on a cache-off server, then twice on a
cache-on server, plus `bench_cache --require-cold --repeats 2 --streams 2` with the cache on. On one RTX PRO 6000
(600 W, `--precision checkpoint --context 65536 --parallel 4`), `moe-fp4`:

| build | resumed chats equal to fresh | bench_cache with the cache on |
| --- | --- | --- |
| main | 25/42 | not qualified (an 8191-token resume gives other tokens) |
| main + `patches/parity` | **42/42** | qualified (resumes at 8128) |

A GB10 gives the same: 42/42 and qualified. Every ABBA cold cell now runs this `bench_cache` check on the arm's own
prompt cache (testkit 0.4.3).

Cost, measured on the same 6000 (A B B A, a fresh server a cell, cache off, tok/s), main against main + parity:

| arm | cold 8K | cold 32K |
| --- | --- | --- |
| `moe-fp4` | 13,407.3 and 13,331.1 | 13,404.3 and 13,285.7 |
| `moe-fp4` + parity | 13,330.8 and 13,345.9: -0.2% | 13,314.3 and 13,211.0: -0.6% |
| `fast` | 11,414.3 and 11,403.6 | 11,365.4 and 11,279.2 |
| `fast` + parity | 11,375.7 and 11,386.8: -0.2% | 11,249.2 and 11,272.4: -0.5% |
| vLLM 0.34.0 | 11,873.6 | 11,120.1 |

`moe-fp4` stays ahead of vLLM in the same session by 12.3% (8K) and 19.3% (32K). This card runs about 8% under the
Colab 6000 the earlier sections measured, main included. On a GB10, `moe-fp4` cold 8K 3,111 and 32K 3,055 against
main's 3,114 and 3,063 (-0.1%, -0.3%). Unset, `optimised` gives main's cold rows on both builds (8K `16307318fc93`,
32K `15ff5ab0b668`). Since short prompts now take the levers too, `moe-fp4` no longer reproduces `w4a4`'s decode
hashes, nor `fast` `default`'s: each has its own row in `gates/hashes.json`, the same with the cache off and on, and
16 concurrent copies agree. Eval gate against `default`: on the 6000 `moe-fp4` MMLU 83.0 (-2.0), HumanEval 82.5 (+0.0), `fast` MMLU 85.0
(+0.0), HumanEval 82.5 (+0.0); on a GB10 `moe-fp4` MMLU 83.5 (-1.5), HumanEval 82.5 (+0.0).

The soak's two cold 8K probes at a third of their speed ran beside prompt passes their clients had left (a 9,389-token
chat and a dropped one, `client-left` after 8.8 s): the soak waited for its clients, not for the server. On the 6000,
cold 8K alone, beside a short chat and beside a dropped client gives 13,199, 13,099 and 13,276 tok/s. testkit 0.4.4's
probes wait until the server's `/v1/load` is idle.

## GDN v3.1 on wide parts

`patches/gdn-v31` reworks the v3 form, on top of `patches/parity`:

- `fn_gdn_wy_front` takes 64 rows a block in 8-row steps (8 KB of shared memory).
- `fn_gdn_wy_pl3` stores W, U and P straight from registers, at two blocks an SM.
- The gated norm leaves `fn_gdn_wy_rec3` again: the fused 2-CTA form doubled rec3 on the 6000. rec3 runs its
  recurrence blocks, and on a part with 16 SMs to spare, norm blocks follow it chunk by chunk through ready counts
  that pl3 zeroes; with fewer spare SMs `fn_gdn_norm_bf16` runs after it.

A GB10 keeps fused WY, bit for bit: cold rows, the 12 decode hashes and the speed are the same as without it.

Measured on one RTX PRO 6000 (Server Edition, 600 W, a host on its own, served `--context 65536 --parallel 4`,
O N N O, a fresh server a cell, cold prompts, tok/s), main (with `patches/parity`) against main with
`patches/gdn-v31`:

| arm | cold 8K | cold 32K |
| --- | --- | --- |
| `moe-fp4` | 13,340.0 and 13,367.5 | 13,311.7 and 13,292.8 |
| `moe-fp4` + v3.1 | 13,785.5 and 13,738.5: **+3.1%** | 13,654.7 and 13,687.8: **+2.8%** |
| `fast` | 11,306.8 and 11,352.6 | 11,270.8 and 11,268.7 |
| `fast` + v3.1 | 11,672.3 and 11,661.3: **+3.0%** | 11,582.0 and 11,589.1: **+2.8%** |

This host runs about 8% under the Colab one on every build, so compare rows within this table. nsys of one cold 8K
pass: GDN 70.9 ms with v3 and 52.6 ms with v3.1 (rec3 37.0 to 25.2, pl3 20.6 to 17.3, front 13.3 to 10.0); the kernel
sum is 520.3 and 501.0 ms. Unset, `optimised` gives the same cold rows on both builds (8K `16307318fc93`, 32K
`15ff5ab0b668`). With v3.1 the levered tokens change, so `fast` and `moe-fp4` take new decode rows in
`gates/hashes.json`; each is the same with the prompt cache off and on, and 16 copies of one prompt give one output.
A resumed prompt still gives the fresh prompt's tokens (42/42 chats, `bench_cache --require-cold` qualified). The WY
contract passes on sm_120 (5 kernels). Eval gate on the 6000 against `default`: `moe-fp4` MMLU 83.5 (-1.5),
HumanEval 82.5 (+0.0); `fast` MMLU 85.5 (+0.5), HumanEval 82.5 (+0.0). On a GB10 (`moe-fp4` cold 8K 3,094.6 and
3,097.4 without, 3,094.6 and 3,106.1 with; 32K 3,029.5 and 3,047.8 without, 3,041.2 and 3,009.2 with) the tokens
are unchanged and the eval gate passes (MMLU 83.5, HumanEval 82.5).

## HC_SLOT16 in shared verify passes

On a 6000, `fast` failed the nondeterminism gate: 16 copies of `fibonacci-raw` gave 2 to 5 greedy and 2 to 4 sampled
outputs over 8, and only `TF_FLASHNEXT_HC_SLOT16=0` passed. Under `MOE_RT4`, `HC_SLOT16` chose the bf16 rows by a
pass's row count (64 or more), decode and verify windows included, where `MOE_FP4`'s passes needed a prompt pass. A
round's drafted windows share verify passes of up to 64 rows, so a stream's window took the bf16 rows only when its
batchmates filled a pass to exactly 64 rows. `patches/hc-slot16-det` keeps the bf16 rows to prompt passes under both;
prompt passes and single-stream bits are unchanged.

Measured on one RTX PRO 6000 (served `--context 16384 --parallel 12`, GPU 0):

- Unpatched, `fast`'s nondeterminism gate fails with verify passes up to 64 rows and passes 3/3 with
  `TF_FLASHNEXT_WINDOW_ROWS=63`. A logging build shows every bf16 pass in a failing run is a 64-row verify pass.
- `tf-cuda-test flashnext-windows` under `fast`'s switches: unpatched, four 16-row windows in one shared verify differ
  from each window alone (1,985,995 of 1,986,560 score words); patched, all 10 shapes are byte-exact.
- Patched, `fast` passes hashes (12/12) and nondeterminism 3/3; `moe-fp4` and `default` keep their 12/12 and pass
  nondeterminism. The cold 8K row (`da812e06023f`) and the decode rows (`08d8c8c19f06`, `b503ba66daa9`) are unchanged.
- A quick O F F O on `fast` and one more O cell, a fresh server a cell: cold 8K 11,329 and 11,311 unpatched (the
  first O cell, 7,623, left out), 11,209 and 11,235 patched; x1 code 220.2 and 218.9 against 222.6 and 220.4, chat
  156.4 and 154.9 against 157.3 and 157.2 tok/s. Prompt passes run the same kernels on both builds.

## Solo prompt passes beside a paged window

`TF_FLASHNEXT_CHUNK_SOLO=8192` could not boot beside a full 262,144-token window on pages
(`TF_FLASHNEXT_KV_PAGES=256`, `TF_FLASHNEXT_KV_PAGES_ALL=1`, `--parallel 8`, the `moe-fp4` stack, 3.0 GiB reserve):
`--parallel 8 needs 3.55 GiB for its other streams' fixed parts, state runs and a page each, and the CUDA memory
budget leaves 9.71 GiB`. The plan sets one window of pages aside first (1,025 pages, 7.52 GiB), then a fixed part, a
page and a state run for each other stream. Each pool lane carved its MTP head's buffers at the engine's chunk, so its
run held 8,192 rows of main-model streams (160 MiB of a 65-page run), and the pass scratch grew 552 KB a row.
`patches/solo-pages` makes three cuts; tokens and kernels are unchanged:

- A pool lane's head keeps a window of rows. A wider prompt chunk streams through one engine buffer at the chunk,
  because a pass runs one lane's chunk at a time. The last row moves into the head for the first draft. A run is 44
  pages.
- One GPU's scratch leaves out the four rank buffers that only a `--tp 2` collective reads (39,936 bytes a row).
- The n-gram block's keys and gated rows go in the expert outputs `y` (40,960 bytes a row). The block runs after the
  write-back has read `y` and before the next experts write it, where the GDN already uses `y` as work.

Measured on one RTX PRO 6000 (GPU 0), engine tree `75187db1`, a fresh server a cell, cold prompts, tok/s:

- With `CHUNK_SOLO=8192`, the 262K x 8 paged stack boots: `the engine's own and 7 more taking 1363 pages of 256 rows
  (10.00 GiB) as they need them (enough for 1 at a 262144-token window), 24 MiB fixed each, of 10.2 GiB left after a
  3.0 GiB reserve; prompts in passes of up to 8192 rows`. Cold 8K `4fbb686c`, 32K `967812e7` and x1 `69f87f19` /
  `06dbf8a5` are unchanged.
- Paired against `moe-fp4` (16384 x 12, 2.75 GiB reserve) on the same binary, M C C M: cold 8K 13,499, 13,741,
  13,580 and 13,577. An earlier round read 13,276, 9,221, 13,775 and 13,741, but its first C cell ran beside a host
  test build and three slow repeats. With `CHUNK_SOLO=4096`, this stack ran 2.2% below `moe-fp4`.
- `default` and `moe-fp4` keep their 12/12 hashes and pass nondeterminism.
- `moe-fp4` A B B A against tree `05f54cda`, two rounds: cold 8K 13,717, 13,623, 13,639 and 13,705, then 13,672,
  13,654, 13,673 and 13,477. The x1 suite's best tok/s is x1.001 (95% 0.999-1.002) and x1.002 (1.001-1.003).

## The n-gram stall at layer 1

A prompt pass gathers its n-gram (PLE) rows on the host while layer 0 runs, and layer 1 waits for them: on a 6000,
77-83 ms of a cold 8K pass (13%). The main thread joined the gather, then each upload went through the engine's
private pinned copy, whose spares are capped at 64 MB, so a 64 MB bounce was pinned and freed every pass (27 ms).
`patches/ple-stall`, always on and bit for bit: a pass's staged uploads copy from the scratch's pinned buffer in place
(its fence keeps those bytes until the copies read them; a copy during capture is refused as before), and the gather
hashes and sums its rows on the PLE worker pool, each row in one thread's order.

One RTX PRO 6000 (600 W), main against main with the series, the recipe's profiles A B B A, then `moe-fp4` at
`--context 65536 --parallel 4` O N N O for 32K; a fresh server a cell, cold prompts, tok/s:

| arm | cold 8K | cold 32K |
| --- | --- | --- |
| `moe-fp4` | 13,558 and 13,648 | 13,628 and 13,667 |
| `moe-fp4` + ple-stall | 14,775 and 14,583: **+7.9%** | 14,606 and 14,676: **+7.3%** |
| `fast` | 11,664 and 11,735 | |
| `fast` + ple-stall | 12,458 and 12,453: **+6.5%** | |

Decode (x1 suite, x12 mixed) is unchanged within noise. Every profile keeps its 12 hashes and cold rows (8K
`16307318`, `da812e06`, `4fbb686c`; 32K `967812e7`) and passes nondeterminism; resumed prompts match fresh (42/42);
eval as main (`moe-fp4` MMLU 83.5, HumanEval 82.5; `fast` 85.5, 82.5); a 30-minute `moe-fp4` soak is stable (1,891
requests, none failed). A GB10 gains +2.0% cold 8K and +2.1% 32K, tokens unchanged: its longer pass hides most of the
gather. About 43 ms remain at layer 1: the gather's reads miss the page cache and its sort is serial.

## One shard a rank

`patches/tpx` cuts one shard a rank at load (heads, value heads, experts, the shared expert, vocabulary columns) for any
`--tp`; on one GPU it is the whole model, every launch unchanged, and the load code it changes links after `.text` so
decode code keeps the base build's addresses ([docs/PERFORMANCE.md](docs/PERFORMANCE.md#one-shard-a-rank)).
Its 0003 adds the all-reduce shards need: a BF16 sum in fixed rank order, the same bits on every rank and run, one-shot
over peer buffers up to 256 KiB (4.5 us a row on two 6000s, graph-replayed) and NCCL above (1.15 ms for 42 MB). One
GPU never calls it; N=2 and N=3 over two GPUs are exact ([numbers](docs/PERFORMANCE.md#n-rank-all-reduce)).

## The `moe-fp4` profile

`TF_FLASHNEXT_MOE_FP4` (`patches/moe-fp4`) replaces the `--precision checkpoint` prompt routed experts with SM120/SM121
1D-TMA warp-specialized SwiGLU (`BM=64, BN=128, BK=256`, staging tiled inputs in `s.ple_part` with zero extra VRAM)
and a W-resident TMA down kernel (`K <= 640`, reading each expert's down weights once into shared memory per column
tile) that exposes both fp32 and `HC_SLOT16` bf16 epilogues. Unset, its image is not loaded and `default` and `w4a4`
keep their recorded 12/12 decode hashes and cold 8K hashes (`16307318fc93`, `f95c702eb707`) bit-for-bit.

Measured on one GB10 (served `--context 65536 --parallel 4`, ABBA, a fresh server a cell, cold prompts, tok/s):

| arm | cold 8K | cold 32K |
| --- | --- | --- |
| `fast` (`HC_SLOT16` + `GDN_WY`) | 2,502.4 and 2,500.7 | 2,430.7 and 2,427.7 |
| `moe-fp4` (`fast` + `--precision checkpoint` + `MOE_FP4`) | 2,737.7 and 2,729.2: **+9.3%** | 2,635.7 and 2,636.8: **+8.5%** |

In fp32 mode (`optimised` + `--precision checkpoint` + `MOE_FP4`, without `HC_SLOT16`/`GDN_WY`), it matches `w4a4`'s
12/12 decode hashes and cold 8K hash (`f95c702eb707`) bit-for-bit at 2,520.7 tok/s (8K) and 2,444.1 tok/s (32K).
Stacked with `fast` (`moe-fp4`), it matches `w4a4`'s 12/12 decode hashes, 16 concurrent copies agree, and cold rows
give one answer each (8K `2005ef346f93`, 32K `421db922074b`). The `moe_fp4` kernels pass the engine's kernel contract
(3 kernels pass gates 1 to 4, 4 planted controls caught, 8 live register/shared-memory limits exact; all 6 `ck swiglu`
kernels pass unchanged). Eval on the full `moe-fp4` stack against `default`: refusal 0/50, over-refusal 0/30, MMLU
84.5% (-0.5 vs `default`, +1.5 vs `w4a4`), HumanEval 80.0% (-2.5 vs `default`). Not yet measured on a 6000.

`moe-fp4` inherits `fast`'s `QSA_TC`. On one GB10, same serve flags, ABBA (`moe-fp4` without it, M; with it, MQ):

| arm | cold 8K | cold 32K |
| --- | --- | --- |
| M (`fast` less `QSA_TC` + `--precision checkpoint` + `MOE_FP4`) | 2,741.3 and 2,738.1 | 2,651.1 and 2,653.4 |
| MQ (`moe-fp4` as shipped here) | 2,762.3 and 2,758.5: **+0.8%** | 2,699.6 and 2,700.8: **+1.8%** |

MQ matches `w4a4`'s 12/12 decode hashes and M's cold 8K `2005ef346f93`; cold 32K gives one answer, `f509e1834c68`. Eval of MQ against `default`: refusal 0/50,
over-refusal 0/30, MMLU 84.5%, HumanEval 80.0%, the same as M.

`patches/moe-fp4` 0003 upgrades the kernels bit-for-bit identically: persistent `(it, ct)` tile scheduling across
both SwiGLU (`BM=64, BN=128, BK=256`, 3 stages, double-buffered TMA epilogue, 96 regs) and 5-stage streaming down
(`BM=64, BN=128, BK=128`, 5 stages, 16-byte `__stcs` stores, 95/99 regs, matching CUTLASS's SM120 tile and stage
count), warp-coalesced `__stcs` gather (40 regs), and no `tf_moe_fp4_spans` pass (48 fewer launches per pass, zero
register spills on `sm_120a` and `sm_121a`, eliminating static `(e, ct)` 188-SM load imbalance from 1.81x to 1.00x on
Zipfian routing).

Measured on one GB10 (served `--context 65536 --parallel 4`, ABBA, a fresh server a cell, cold prompts, tok/s):

| arm | cold 8K | cold 32K |
| --- | --- | --- |
| `fast` (`HC_SLOT16` + `GDN_WY` + `QSA_TC`) | 2,519.2 and 2,520.0 | 2,478.2 and 2,475.1 |
| `moe-fp4` (with `patches/moe-fp4` 0003) | 2,842.6 and 2,831.1: **+12.6%** | 2,783.5 and 2,767.7: **+12.1%** |

All hashes remain bit-exact with 0001/0002: off-path `default` keeps 12/12 decode hashes and cold 8K `16307318fc93`;
without `QSA_TC` cold 8K is `2005ef346f93` (2,826.6 tok/s) and cold 32K is `421db922074b` (2,728.5 tok/s); with
`QSA_TC` (`moe-fp4` as shipped) cold 8K is `2005ef346f93`, cold 32K is `f509e1834c68`, `w4a4` decode hashes match
12/12, and 16 concurrent copies agree. On `nsys` 8K on one GB10, routed MoE drops from 859.3 ms (`fast`) and 567.2 ms
(0001/0002) to 482.0 ms (`gather_a` 36.1 + `swiglu_256` 248.1 + `down_s5_bf16` 197.8 ms). The upgraded kernels pass
the engine's kernel contract on `sm_121` (3/3 pass gates 1 to 4, 4/4 planted controls red, 7/7 live register/smem
limits exact; all 6 `ck swiglu` kernels pass unchanged). Not yet measured on a 6000.

## Defaults taken

- **`fast` and `moe-fp4` serve with `TENSORFOLD_MEMORY_RESERVE_GIB=2.75`** (`fast`'s settings, which `moe-fp4` inherits), not the engine's default
  reserve of 1/32 of the card. On one RTX PRO 6000 (Server Edition, driver 580.178.04) its `--precision checkpoint`
  weights take 79.55 GiB, and `--parallel 12` at 16384 tokens needs 11.36 GiB for its streams: the default 3.06 GiB
  reserve leaves 11.29 GiB and the boot is refused, 2.9 GiB leaves 11.36 GiB and is still refused, 2.75 GiB boots
  with 11.5 GiB (87,267 MiB in use). Three 30-minute soaks of `moe-fp4` with the prompt cache on ran at 2.75 GiB and
  came back STABLE. The 16384 x 12 shape is unchanged. No other profile sets the reserve: `agent` (262,144 x 8)
  boots on the same card with the default, 13.95 GiB of K/V pages after a 3.0 GiB reserve (83,711 MiB in use).
  The recipe's hardware is `rtx6000x1`; a copy run on a unified-memory part should drop this setting. `fast` (the
  same levers in the pack's own math) is refused the same way at the default (11.36 GiB needed, 11.29 left) and boots
  at 2.75 GiB with 11.5 GiB; `default`, `optimised` and `agent` boot at the default (79,869 / 82,563 / 83,711 MiB).

## Gates

`gates/hashes.json` holds the shipped pack's token hashes on one 6000 (`*`, and the `w4a4`, `fast` and `moe-fp4` rows)
and the cold 8K row the bench's `cold.*` cell needs; `gates/spark.hashes.json` holds the same prompts' hashes on a
GB10 (equal), and `gates/control.hashes.json` the earlier reference on the control pack, which this pin reproduces.
`gates/conformance.json` is the conformance profile upstream's `tools/conformance.py` runs against the served window.
The refusal and quality side has its own harness in [`eval/`](eval/README.md): deterministic suites scored against any
served endpoint, both packs with identical flags, aggregates only in the committed [report](eval/REPORT.md).

## Run

From the repository root (`recipe` is `bin/recipe`):

```sh
recipe prepare --kit-dev --recipe qwen-flash-abliterated-rtx6000x1 ENGINE                # fetch the pin, apply the series, build
recipe check --kit-dev qwen-flash-abliterated-rtx6000x1 --tree ENGINE                    # rules C1-C9 against the pin
recipe serve --kit-dev --recipe qwen-flash-abliterated-rtx6000x1 default ENGINE MODEL    # check, render, launch
```

A run from this repository's checkout passes `--kit-dev` and stamps its receipts `dev:`; the clean runs are
the ones a `recipe kit` bundle makes, whose kit release carries the pinned revision's `REVISION` file. The
GPU runs in the RUNBOOK bench and gate from a bundle for exactly that reason.
