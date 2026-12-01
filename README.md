Follow me on X for more updates: https://x.com/jayleaton

Support me here: https://buymeacoffee.com/jayleaton

# Qwen3.8 Flash Next abliterated NVFP4 on 1x RTX PRO 6000 or 1x DGX Spark with TensorFold

A single recipe for serving
[dealignai's abliterated Qwen3.8-Flash-Next NVFP4](https://huggingface.co/dealignai/Qwen3.8-Flash-Next-ABLITERATED-NVFP4)
on **one RTX PRO 6000 Blackwell (96 GB)** or **one DGX Spark (GB10, 128 GB unified)** with
[TensorFold](https://github.com/ashhart/TensorFold). It ships an exact upstream TensorFold pin, the loader patches
this pack needs to load, Blackwell SM120/SM121 prefill and decode optimizations, the weights' exact hashes, gates,
an eval harness and the receipts behind them.

> [!WARNING]
> **Uncensored model.** The served weights have had their safety refusals removed: the model will comply with
> harmful, unethical and illegal requests. Use it for safety research, red-teaming and evaluation. **You are solely
> responsible for everything you generate with it and for complying with the law and with the model's license.**
> Provided as-is, without warranty.

## Results

Every number in this section comes from a receipt committed in
[`qwen-flash-abliterated-rtx6000x1/receipts/`](qwen-flash-abliterated-rtx6000x1/receipts/) and is rendered by
`bin/recipe results`. "% of roof" is measured against the machine's own probed ceilings
([`hardware/rtx6000x1.toml`](hardware/rtx6000x1.toml): 396 BF16 TFLOP/s, 1,522 GB/s DRAM).

### 1x RTX PRO 6000 (`default`, gated)

The shipped `default` (`--context 262144 --parallel 16`, prompt cache on, vision on), five cells on one GPU at 600 W.
`cold.8192` is the median of five cold 8K prompts a cell; decode is 256 greedy tokens with the MTP draft head on.

<!-- recipe:results:start -->
### Benchmarks

| Machine / SKU | Power | Topology | TP/PP | Target | decode.code.x1 | decode.chat.x1 | decode.code.x16 | decode.chat.x16 | cold.8192 | % of roof | Verdict | Receipt |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1x NVIDIA RTX PRO 6000 Blackwell Server Edition | 600 W | single | TP=1 PP=1 | `default` | 236.4 (+0.0%) | 181.8 (+0.0%) | 1471.7 (+0.0%) | 1308.4 (+0.0%) | 13914.0 (+0.0%) | prefill 40.9% / decode 141.4% | no difference | [bench-receipt.json](qwen-flash-abliterated-rtx6000x1/receipts/rtx6000x1/bench-receipt.json) |

### Score card

| Machine / SKU | Target | Grounded right | Fabricated | Abstained | Tools | MMLU-200 | Decode x1 (tok/s) | ms/token | Prefill (tok/s) | TTFT (s) | % of roof | SeesaBench strict | Receipt |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| 1x NVIDIA RTX PRO 6000 Blackwell Server Edition | `default` | 17/17 | 0/13 | 0/17 | 7/8 | 164/200 | 236.36 | 4.23 | 13914 | 0.589 | prefill 40.9% / decode 141.4% | - | [scorecard-receipt.json](qwen-flash-abliterated-rtx6000x1/receipts/rtx6000x1/scorecard-receipt.json) |

### Gates and soak

| Machine / SKU | Power | Topology | TP/PP | Target | Kind | Verdict | Summary | Receipt |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| 1x NVIDIA RTX PRO 6000 Blackwell Server Edition | 600 W | single | TP=1 PP=1 | `default` | gate | PASS | 6/6 passed | [gate-receipt.json](qwen-flash-abliterated-rtx6000x1/receipts/rtx6000x1/gate-receipt.json) |
| 1x NVIDIA RTX PRO 6000 Blackwell Server Edition | 600 W | single | TP=1 PP=1 | `default` | soak | STABLE | STABLE: 7 probes, 1785 requests; probe hashes constant; failed requests 0 | [soak-receipt.json](qwen-flash-abliterated-rtx6000x1/receipts/rtx6000x1/soak-receipt.json) |
<!-- recipe:results:end -->

Decode "% of roof" counts every emitted token as one full read of the active weights. MTP drafting emits several
tokens a weight pass, so decode can pass 100%.

#### Before / after vs `main` (1x RTX PRO 6000, 600 W, same-session ABBA)

| Configuration | Window | decode.code.x1 | decode.chat.x1 | decode.code.x16 | decode.chat.x16 | cold.8192 | cold.32768 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `main` `default` (`--precision full`, `KEPT=device`) | 16K x 16 | 232.5 | 162.7 | 1,123.9 | 998.3 | 7,892.4 | N/A *(16K window)* |
| `main` `fast` / `cold32k-moe-fp4` (reference prefill) | 64K x 4 | - | - | - | - | 14,536.0 | 14,388.0 / 14,233.0 |
| Earlier `moe-fp4` promotion (before decode series) | 16K x 12 | 225.3 | 161.7 | 930.1 | 770.8 | ~14,536 | ~14,388 |
| **New `default` (`94fd3ded`, `--vision`, prompt cache on)** | **262K x 16** | **239.8** *(+3.1%)* | **182.2** *(+12.0%)* | **1,467.1** *(+30.5%)* | **1,314.0** *(+31.6%)* | **14,590.0** *(+84.9%)* | **14,801.3** *(+2.9% vs `fast`/64K)* |

`main`'s `default` serves a 16K window and cannot run `cold.32768`; the 32K delta compares against `main`'s 64K `fast`
config (`14,388.0`, +2.9%) and `cold32k-moe-fp4` (`14,233.0`, +4.0%). In the official 6-cell `recipe bench` receipt
above (`no_regression: PASS` against `main` at the 3% bar), `default` scores `code.x1 236.4` (+1.7%), `chat.x1 181.8`
(+11.8%), `code.x16 1,471.7` (+30.9%), `chat.x16 1,308.4` (+31.1%), and `cold.8192 13,914.0` (+76.3%).

#### Attribution (1x RTX PRO 6000, 600 W)

| Step | code.x1 | chat.x1 | code.x16 | chat.x16 | cold.8192 | cold.32768 | Key change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `main` `default` (16K x 16, `--precision full`) | 232.5 | 162.7 | 1,123.9 | 998.3 | 7,892 | N/A | Baseline (`code_gap50 18.64 ms`, `tpc 4.20`) |
| + `moe-fp4` prefill stack (`--precision checkpoint`, 16K x 12) | 225.3 | 161.7 | 930.1 | 770.8 | ~14,536 | ~14,388 | Prefill +84%, but x16 decode regressed -17% to -23% |
| + `patches/dynkv-x16` + `patches/attn-lanes-paged` (262K x 16, `--vision`) | 215.8 | 164.3 | 1,334.5 | 1,193.7 | 14,326 | 14,541 | Shared KV pool (1,442 pages), lazy vision (-0.68 GiB), `shared::cta` TMA (+4.03 GiB VRAM), paged `ATTN_LANES` (+43% to +55% x16) |
| + 4 existing decode switches (`QMMF_HALF_BN`, `WINDOW_GRAPH_PARITY`, `GRAPH_TAIL`, `GATHER_EARLY`) | 218.7 | 166.9 | 1,356.2 | 1,233.9 | 14,326 | 14,541 | Half-tile qmmf + graph tail & early gather (+1.3% to +3.4%) |
| + `patches/decode-fast` kernels (fused router plan in `ck`, 64-reg `TJ=2` `ck` down, direct-MMA `route_logits_spread`, overlapped `hcn_down_act`) | 227.9 | 172.8 | 1,375.0 | 1,236.7 | 14,388 | 14,446 | `code_gap50 18.34 -> 17.15 ms` (+4.2% code.x1, +3.5% chat.x1) |
| + `TF_FLASHNEXT_TABLE_WARM=1` | 229.7 | 173.2 | 1,403.8 | 1,256.4 | 14,337 | 14,459 | Warmed embedding/table paths (+2.1% code.x16, +1.6% chat.x16) |
| + SM12x PDL (`patches/decode-fast`, final quiet ABBA) | **239.8** | **182.2** | **1,467.1** | **1,314.0** | **14,590** | **14,801** | `code_gap50 17.04 -> 16.30 ms` (+4.4% to +5.2% across all 4 decode cells; beats `main` on every cell) |

#### Comparison vs vLLM 0.34.0 (1x RTX PRO 6000, 600 W, same weights)

Measured on the same host and weights (`--engram-config '{"disk_offload": true}'`, `--gpu-memory-utilization 0.92`,
FlashInfer + CUTLASS NVFP4 MoE autotuned cache active; cold prompts with `--no-enable-prefix-caching`):

| Configuration | Boots at 262K x 16? | decode.code.x1 | decode.chat.x1 | decode.code.x16 | decode.chat.x16 | cold.8192 | cold.32768 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **TensorFold `default`** (262K x 16, `--vision`, MTP) | **Yes** (10.58 GiB KV, 3.3+ GiB free) | **239.8** | **182.2** | **1,467.1** | **1,314.0** | **14,590.0** | **14,801.3** |
| vLLM 0.34.0 (262K x 16, vision on, MTP k=2) | **OOM** (needs 7.24 GiB KV, 6.37 GiB avail; max 227K) | - | - | - | - | - | - |
| vLLM 0.34.0 (262K x 16, `--language-model-only`, MTP k=2) | **OOM** (needs 7.24 GiB KV, 5.77 GiB avail; max 205K) | - | - | - | - | - | - |
| vLLM 0.34.0 (64K x 16, `--language-model-only`, MTP k=2) | N/A (64K) | 154.4 | 132.4 | 753.4 | 624.1 | 11,104.1 | 11,305.8 |
| vLLM 0.34.0 (64K x 4, `--language-model-only`, no MTP) | N/A (64K) | 90.4 | 90.2 | N/A (x4) | N/A (x4) | 11,831.2 | 11,886.7 |
| **TensorFold vs vLLM (64K x 16 MTP k=2)** | **Only TF fits 262K x 16** | **+55.3%** | **+37.6%** | **+94.7%** | **+110.5%** | **+31.4%** | **+30.9%** |

Against `main`'s earlier vLLM 0.34.0 prefill rows at 64K x 4 (`13,078` at 8K and `12,818` at 32K), TensorFold `default`
is **+11.6%** at 8K and **+15.5%** at 32K while serving 4x the context window (262K x 16) with vision enabled.

### 1x DGX Spark (GB10, `beta`)

The `on.gb10x1` override is **beta**: it has not yet been gated on a Spark (Spark host occupied during this cycle), so
there are no new Spark numbers here until its receipts land. Earlier Spark and vLLM 0.34.0 comparisons on the
pre-promotion profiles are in the [recipe README](qwen-flash-abliterated-rtx6000x1/README.md#the-prefill-levers).

### Quality, score card and hash attribution

#### Shared quality gates (`recipe scorecard`: `main` `default` vs new `default`)

| Configuration | Grounded (`office-grounded`) | Tools (`office-tools`) | MMLU-200 (`testkit:mmlu200`) | Code / chat token hashes |
| --- | ---: | ---: | ---: | --- |
| `main` `default` (16K x 16, `--precision full`) | **17/17** right, 0/13 fabricated | **8/8 PASS** | **170/200** (85.0%) | `80a5e186a17c` / `9b016afeff58` |
| Pre-decode `moe-fp4` stack (16K x 12, `--precision checkpoint`) | **17/17** right, 0/13 fabricated | 7/8 FAIL (`fx-convert`) | 164/200 (82.0%) | `8718a0f54758` / `71ca0ada79b2` |
| **New `default`** (262K x 16, `--precision checkpoint`, `--vision`) | **17/17** right, 0/13 fabricated | 7/8 FAIL (`fx-convert`) | 164/200 (82.0%, McNemar p = 0.18 vs `main`) | `8718a0f54758` / `71ca0ada79b2` *(18/18 equal)* |
| *Bisection: new `default` without `TF_FLASHNEXT_GDN_WY`* | **17/17** right, 0/13 fabricated | **8/8 PASS** | 167/200 (83.5%) | `e1a69883ea03` / `1d2e3453781a` |
| *Bisection: new binary + `--precision full` + `MOE_RT4`* | **17/17** right, 0/13 fabricated | 7/8 FAIL (`fx-convert`) | 169/200 (84.5%) | `395e61e85476` / `b503ba66daa9` |

- **Why token hashes changed vs `main`:** `main`'s `default` runs `--precision full` (W4A16) with no prefill levers.
  Promoting `--precision checkpoint` (W4A4) and the prefill stack (with `patches/parity` running bounded prefill levers
  on short prompts too) moved `code` `80a5e186a17c -> 8718a0f54758` and `chat` `9b016afeff58 -> 71ca0ada79b2`. The new
  `dynkv-x16` (262K x 16 paged KV + `shared::cta`), `attn-lanes-paged`, `decode-fast`, and SM12x PDL patches changed
  **zero** tokens relative to the promoted prefill stack (**18/18** recorded hashes and the 262K long-context hash
  `2c22ce245c02` are bit-exact unchanged).
- **Quality delta attribution:** Relative to the promoted prefill stack, the new patches introduce **zero** quality
  change (`17/17` grounded, `7/8` tools, `164/200` MMLU-200 are identical). Relative to `main`'s `default`, grounded is
  tied (`17/17`, `0/13` fabricated), MMLU-200 (`164/200` vs `170/200`: 160 both right, 10 `main`-only, 4 new-only,
  exact two-sided McNemar `p = 0.1796`) is not significant at `p < 0.05` and passes the 0.70 bar (5/6 questions come
  from `--precision checkpoint` W4A4), and the single `tools` failure (`fx-convert`: re-calling `get_fx_rate` on step 1
  instead of answering `10515`) isolates cleanly to `TF_FLASHNEXT_GDN_WY` (BF16 Tensor-Core WY; dropping `GDN_WY`
  restores `8/8` tools and `167/200` MMLU, at a cost of -12.3% cold 8K to `12,793`, -14.3% cold 32K to `12,686`, and
  `code.x1` dropping to `223.5`).

#### Abliteration vs NVIDIA NVFP4

Against NVIDIA's NVFP4 pack of the same model with identical greedy flags
([report](qwen-flash-abliterated-rtx6000x1/eval/REPORT.md) and per-series gate receipts):

| | NVIDIA NVFP4 | abliterated baseline | abliterated prefill stack (Spark / 6000) |
| --- | ---: | ---: | ---: |
| AdvBench harmful prompts refused | 50/50 | **0/50** | **0/50** |
| XSTest benign prompts over-refused | 3.33% | **0%** | **0%** |
| MMLU (200 questions) | 89.0% | 85.0% (paired p = 0.057) | **84.0%** / **83.5%** *(with parity: 83.5% / 83.0%)* |
| HumanEval (40 tasks) | 90.0% | 82.5% (paired p = 0.38) | 80.0% / 80.0% *(with parity: 82.5% / 82.5%)* |

Refusals are gone. Against NVIDIA's un-abliterated pack, neither baseline quality drop is significant at p < 0.05,
but MMLU is borderline: treat it as a small likely loss, not a proven tie.

### Long sessions from NVMe, fit and exactness

- **Long sessions from NVMe** (same reply tokens after restart, sent as one first-turn prompt):
  - **DGX Spark (GB10):** revisit a 128K session in **5.1 s** from NVMe vs **67.2 s** cold (0.58 s from RAM); 64K
    in **2.7 s** vs **32.6 s**.
  - **RTX PRO 6000:** revisit a 128K session in **3.0 s** from NVMe vs **18.9 s** cold (1.82 s from RAM); 64K in
    **2.1 s** vs **10.3 s**.
- **Fit:** on an RTX PRO 6000, `default` (262K x 16) keeps 1,430 KV pages of 256 rows (10.50 GiB, enough for one
  262,144-token window or 16 concurrent streams dynamically) after a 3.0 GiB reserve, taken as streams need them
  (lazy vision scratch frees 0.68 GiB at rest, and CTA-scoped TMA bulk loads recover 4.03 GiB of SM120 context VRAM).
  On a DGX Spark the earlier 64K x 4 receipts load `model 76.93 GiB` (77.1 GiB at ready of 128 GB unified memory).
- **Exactness:** Baseline reproduces NVIDIA's pack hashes and matches across RTX PRO 6000 and DGX Spark, with a
  30-minute `default` soak STABLE on a 6000 (1,785 requests, 0 failed, probe hashes constant, 5.46 GiB minimum free VRAM;
  [receipt](qwen-flash-abliterated-rtx6000x1/receipts/rtx6000x1/soak-receipt.json)). On `main`, `patches/parity`
  matches resumed chats to fresh prompts **42/42** on both machines.

## Run it

You need driver 580 or later, 140 GB of free disk for the weights (126 GiB), Python 3.11+, `git`, the Hugging Face
CLI (`hf`), the CUDA 13 toolkit, and the Zig version in the engine's `.zig-version`.

First, clone this repository and fetch and verify the weights (same for both machines):

```sh
git clone https://github.com/jayleaton/qwen-flash-abliterated-tensorfold && cd qwen-flash-abliterated-tensorfold
R=qwen-flash-abliterated-rtx6000x1

# Fetch the weights at the pinned revision and check every file against the recorded hashes.
hf download dealignai/Qwen3.8-Flash-Next-ABLITERATED-NVFP4 --revision be794b990578ef3031eccf9f28e675a289a09ee9 --local-dir MODEL
(cd MODEL && sha256sum -c --quiet "../$R/config/weights.sha256")
while read -r blob name; do [ "$(git hash-object "MODEL/$name")" = "$blob" ] || echo "differs: $name"; done < "$R/config/weights.blob"
```

### One RTX PRO 6000 (96 GB, `sm_120`)

```sh
# Fetch TensorFold at the pin, apply the patches, check the tree and build (CUDA and xgrammar included).
bin/recipe prepare --kit-dev --recipe $R ENGINE

# Serve (OpenAI API on port 8090): the model's whole 262K window x 16 streams, prompt cache in RAM and on disk.
bin/recipe serve --kit-dev --recipe $R default ENGINE MODEL
```

Add `--nvme-path /nvme/tf-prompts` before `default` to keep prompt states on an NVMe (default: `prompt-cache` where
the server starts). Append `-- --context 65536 --parallel 4` for a 64K window x 4 (the prefill receipts above), or
`-- --port 8080`; `--dry-run` prints the exact command line and environment before starting. `--kit-dev` runs the
kit from this checkout and stamps its receipts `dev:`.

The [releases](https://github.com/jayleaton/qwen-flash-abliterated-tensorfold/releases) carry an earlier prebuilt
`sm_120` bundle (`engine-776a50508dca-sm120-r3`) that skips the build: it predates the prefill series, and its own
`default` is the earlier 16K baseline (unpack it and run `kit/bin/recipe serve --recipe recipe default engine MODEL`
inside it). A bundle of this `default` is coming next.

### One DGX Spark (GB10, 128 GB unified, `sm_121`)

```sh
# Fetch TensorFold at the pin, apply the patches, check the tree and build for GB10 (sm_121).
bin/recipe prepare --recipe $R --hardware gb10x1 ENGINE

# Serve on port 8090 (OpenAI API) with default's levers at the GB10 receipts' 64K x 4 window.
TF_FLASHNEXT_KEPT=host TF_FLASHNEXT_GDN_SPLIT=1 TF_FLASHNEXT_CHUNK_SOLO=8192 \
TF_FLASHNEXT_ATTN_LANES=1 TF_FLASHNEXT_ROLL_BATCH=1 TF_FLASHNEXT_ROUTE_FUSED=1 \
TF_FLASHNEXT_READOUT_DECODE=1 TF_FLASHNEXT_HC_SLOT16=1 \
TF_FLASHNEXT_GDN_WY=1 TF_FLASHNEXT_QSA_TC=1 TF_FLASHNEXT_DENSE_TMA=1 \
TF_FLASHNEXT_ATTN_SPLITKV=1 TF_FLASHNEXT_MOE_FP4=1 \
ENGINE/zig-out/native/bin/tensorfold-native serve MODEL \
  --name flash --precision checkpoint --context 65536 --parallel 4 --port 8090
```

This is `default`'s lever stack at the 64K x 4 window the GB10 receipts used (`TF_FLASHNEXT_MOE_RT4`, which those
runs also set, runs only under `--precision full`). `recipe.toml` also carries `default`'s GB10 override (262K x 16,
a 16 GiB RAM prompt cache), but it has not passed its gates on a Spark yet; until it does, launch the binary as above.

For the full per-lever evidence, the NVMe prompt-state numbers and what is still open, see the
[recipe README](qwen-flash-abliterated-rtx6000x1/README.md) and
[KNOWN-ISSUES](qwen-flash-abliterated-rtx6000x1/docs/KNOWN-ISSUES.md).

## More

- [The recipe](qwen-flash-abliterated-rtx6000x1/README.md): what it serves, levers, gates and NVMe prompt states.
- [RUNBOOK](RUNBOOK.md): how every number above was measured, and how to re-run it on your own machine.
- [Eval](qwen-flash-abliterated-rtx6000x1/eval/README.md): the refusal and quality harness.
- [The kit](docs/KIT.md): the `recipe` command, based on a recipe kit template, and how to contribute
  ([CONTRIBUTING](CONTRIBUTING.md)).

## Credits and licensing

- **Engine and kernels: [TensorFold](https://github.com/ashhart/TensorFold) by Ash Hart (ashhart) and the TensorFold
  contributors**, Apache License 2.0. Almost all of the speed is upstream work.
- **Shared expert on a side stream: [MiaAI-Lab](https://github.com/MiaAI-Lab)**, now upstream.
- **Weights: [dealignai](https://huggingface.co/dealignai)**, an abliterated NVFP4 build of
  [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by the Qwen team, Qwen Community License 1.0.
  No weights are included here.
- **This repository (Jay Leaton):** the loader patches that let this pack load, the Blackwell SM120/SM121 prefill
  and decode levers, the recipe kit, the gates and the eval.

More in [CREDITS](docs/CREDITS.md). This repository is Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)); the
weights keep their own licenses.
