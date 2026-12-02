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

The shipped `default` (`--context 262144 --parallel 16`, prompt cache on, vision on), seven headline cells on one GPU
at 600 W (`decode.code.x1`, `decode.chat.x1`, `decode.code.x16`, `decode.chat.x16`, `cold.8192`, `cold.32768`,
`cold.131072`). Each cold cell is the median of five salted cold prompts; decode is 256 greedy tokens with the MTP
draft head on.

<!-- recipe:results:start -->
### Benchmarks

| Machine / SKU | Power | Topology | TP/PP | Target | decode.code.x1 | decode.chat.x1 | decode.code.x16 | decode.chat.x16 | cold.8192 | cold.32768 | cold.131072 | % of roof | Verdict | Receipt |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1x NVIDIA RTX PRO 6000 Blackwell Server Edition | 600 W | single | TP=1 PP=1 | `default` | 230.7 (+0.0%) | 196.5 (+0.0%) | 1344.7 (+0.0%) | 1231.7 (+0.0%) | 13785.0 (+0.0%) | 14385.8 (+0.0%) | 14024.2 (+0.0%) | prefill 41.3% / decode 144.6% | no difference | [bench-receipt.json](qwen-flash-abliterated-rtx6000x1/receipts/rtx6000x1/bench-receipt.json) |

### Score card

| Machine / SKU | Target | Grounded right | Fabricated | Abstained | Tools | MMLU-200 | Decode x1 (tok/s) | ms/token | Prefill (tok/s) | TTFT (s) | % of roof | SeesaBench strict | Receipt |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| 1x NVIDIA RTX PRO 6000 Blackwell Server Edition | `default` | 17/17 | 0/13 | 0/17 | 8/8 | 163/200 | 231.58 | 4.32 | 13881.25 | 0.59 | prefill 41.5% / decode 145.2% | - | [scorecard-receipt.json](qwen-flash-abliterated-rtx6000x1/receipts/rtx6000x1/scorecard-receipt.json) |

### Gates and soak

| Machine / SKU | Power | Topology | TP/PP | Target | Kind | Verdict | Summary | Receipt |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| 1x NVIDIA RTX PRO 6000 Blackwell Server Edition | 600 W | single | TP=1 PP=1 | `default` | gate | PASS | 9/9 passed | [gate-receipt.json](qwen-flash-abliterated-rtx6000x1/receipts/rtx6000x1/gate-receipt.json) |
| 1x NVIDIA RTX PRO 6000 Blackwell Server Edition | 600 W | single | TP=1 PP=1 | `default` | soak | STABLE | STABLE: 7 probes, 1663 requests; probe hashes constant; failed requests 0 | [soak-receipt.json](qwen-flash-abliterated-rtx6000x1/receipts/rtx6000x1/soak-receipt.json) |
<!-- recipe:results:end -->

Decode "% of roof" counts every emitted token as one full read of the active weights. MTP drafting emits several
tokens a weight pass, so decode can pass 100%.

#### Before / after vs `main` (1x RTX PRO 6000, 600 W, same host)

*PR dependency:* `#42` depends on `#54` (`#54` lands first, correcting `main`'s README from rented-host 550 W
`266.6 / 185.3 / 1,345.6 / 1,199.5` to same-host 600 W `231.7 / 161.5 / 1,116.4 / 981.0 / 7,938` via
`bench-main-readme.json`; `#42` rebases once after `#54 -> #51 -> #52` merge). All `default` numbers below cite the
committed `recipe bench` receipt above (`bench-receipt.json`), not standalone ABBA runs.

*Like-for-like caveat:* The new `default` changes both the engine kernels and the served profile (`--precision
checkpoint`, the prefill/decode kernel stack, `262K x 16` paged KV, `--vision`, and 32 GiB RAM + NVMe prompt cache vs
`main`'s `16K x 16` `--precision full` `default`), so the bottom row reflects combined profile + kernel gains. The
same-config `16K x 16` row isolates pure kernel gains on `#42`'s engine (`cf2e9ef4`) under `main`'s exact flags.

| Configuration | Window / mode | decode.code.x1 | decode.chat.x1 | decode.code.x16 | decode.chat.x16 | cold.8192 | cold.32768 | cold.131072 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `main` `default` (`#54` receipt, `51a06d86`, `--precision full`, `KEPT=device`) | 16K x 16 | 231.7 | 161.5 | 1,116.4 | 981.0 | 7,938.0 | 8,577.9† | 8,170.6† |
| `#42` engine (`cf2e9ef4`) at `main`'s exact `default` flags *(same-config kernel delta)* | 16K x 16 | **242.3** *(+4.6%)* | **171.4** *(+6.1%)* | **1,150.6** *(+3.1%)* | **1,033.1** *(+5.3%)* | 7,899.0 *(-0.5%)* | - | - |
| **New `default` (`bench-receipt.json`, `cf2e9ef4`, `--precision checkpoint`, `--vision`, prompt cache on)** | **262K x 16** | **230.7** *(-0.4%)* | **196.5** *(+21.7%)* | **1,344.7** *(+20.4%)* | **1,231.7** *(+25.6%)* | **13,785.0** *(+73.7%)* | **14,385.8** *(+67.7%)* | **14,024.2** *(+71.6%)* |

*† `main`'s shipped `default` serves a 16K window and cannot run 32K or 128K; `main`'s 32K and 128K baselines come from
same-session `--context 139264 --parallel 1` (`KEPT=device`) on the `main` binary.*

*Note on `cold.8192` (`13,785` receipt vs `14,457` standalone ABBA vs `main`'s `14,536` README):*
- `main`'s prior README `14,536` was `moe-fp4` at `64K x 4` with prompt cache off (`--prompt-cache-gib 0`, rented host);
  on this host `main` reproduces `13,359` on `moe-fp4` and `7,938` on `default` (`16K x 16`, `#54`).
- The ~4.6% gap between `bench-receipt.json` (`13,785.0`) and our standalone ABBA (`14,457.4`) comes from harness
  methodology: `recipe bench` takes the median of 5 distinct salted cold prompts per cell (`COLD_REPEATS = 5`, with
  `first` + `repeated` + `concurrent` writing prompt states to the 32 GiB RAM + NVMe cache) starting immediately after
  `/health` while `TF_FLASHNEXT_TABLE_WARM` is still warming the 51 GB PLE n-gram table in host RAM, whereas the
  standalone ABBA waited for `TABLE_WARM` to finish and ran 1 cold prompt per cell. By `cold.32768` (`14,385.8` vs
  `14,522.0`, -0.9%) and `cold.131072` (`14,024.2` vs `14,099.1`, -0.5%) the two agree within 1%.

#### Attribution (1x RTX PRO 6000, 600 W)

| Step | code.x1 | chat.x1 | code.x16 | chat.x16 | cold.8192 | cold.32768 | cold.131072 | Key change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `main` `default` (`#54` receipt, 16K x 16, `--precision full`) | 231.7 | 161.5 | 1,116.4 | 981.0 | 7,938 | 8,578† | 8,171† | Same-host baseline (`code_gap50 18.60 ms`, `tpc 4.20`, `tools 8/8`) |
| + `#42` engine (`cf2e9ef4`) at `main`'s exact `16K x 16` flags | 242.3 | 171.4 | 1,150.6 | 1,033.1 | 7,899 | - | - | Pure kernel delta: +3.1% to +6.1% decode, flat cold 8K (`unequal=0`) |
| + `moe-fp4` prefill stack (`--precision checkpoint`, 16K x 12) | 225.3 | 161.7 | 930.1 | 770.8 | ~13,359 | ~14,388 | - | Prefill +68%, x16 decode regressed -17% to -23%, `GDN_WY` v3.1 dropped `tools` to 7/8 |
| + `patches/dynkv-x16` + `patches/attn-lanes-paged` (262K x 16, `--vision`) | 215.8 | 164.3 | 1,334.5 | 1,193.7 | 14,326 | 14,541 | - | Shared KV pool (1,430 pages), lazy vision (-0.68 GiB), `shared::cta` TMA (+4.03 GiB VRAM), paged `ATTN_LANES` (+43% to +55% x16) |
| + 4 decode switches (`QMMF_HALF_BN`, `WINDOW_GRAPH_PARITY`, `GRAPH_TAIL`, `GATHER_EARLY`) + `TABLE_WARM` | 218.7 | 166.9 | 1,356.2 | 1,233.9 | 14,337 | 14,459 | - | Half-tile qmmf, graph tail, early gather, PLE table read-ahead |
| + `patches/gdn-wy-v34` (exact FP32 front, 16-bit BF16x2 `pl3`, 3 `__syncwarp` fixes) | 223.1 | 189.1 | 1,306.4 | 1,203.2 | 14,457 | 14,522 | 14,099 | Restores **`tools 8/8 PASS`** and 0 racecheck hazards (`code_gap50 15.73 ms`, `tpc 3.51`) |
| + `patches/decode-fast` (`intra8 SK=8`, pre-route `shared + quant4` overlap, `fp8 sk4`, MTP `HeadKey` graph, stack mmap gather, race-free SM12x PDL; **receipt**) | **230.7** | **196.5** | **1,344.7** | **1,231.7** | **13,785** | **14,386** | **14,024** | `code_gap50 15.73 -> 14.82 ms` (-0.91 ms/round, 100% bit-exact with `v3.4`); **9/9 gate PASS**, `unequal=0` |

#### Comparison vs vLLM 0.34.0 & hardware roofline (1x RTX PRO 6000, 600 W, same weights)

Measured on the same host and weights (`--engram-config '{"disk_offload": true}'`, `--gpu-memory-utilization 0.92`,
FlashInfer + CUTLASS NVFP4 MoE autotuned cache active; cold prompts with `--no-enable-prefix-caching`). TensorFold
column cites the official `bench-receipt.json` numbers above. Prefill roof uses measured `roofbench` ceilings (BF16 466
/ FP8 932 / FP4 1,863 TFLOPS, DRAM 1,538 GB/s); decode roof uses `bytes / 1,538 GB/s` (MTP 1+3 verify round ceiling
`333.3 tok/s` x1, `1,591.5 tok/s` x16; single-token ceiling `149.9` x1, `904.8` x16):

| Cell | vLLM 0.34.0 (best TP=1) | **TensorFold `default`** (`bench-receipt.json`, 262K x 16, `--vision`) | Hardware Roof (measured) | **% of roof** | **x vLLM** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `decode.code.x1` | 154.4 *(64K x 16 MTP k=2)* | **230.7** | 333.3 MTP *(149.9 1-tok)* | **69.2%** *(153.9% 1-tok)* | **1.49x** |
| `decode.chat.x1` | 132.4 *(64K x 16 MTP k=2)* | **196.5** | 333.3 MTP *(149.9 1-tok)* | **59.0%** *(131.1% 1-tok)* | **1.48x** |
| `decode.code.x16` | 753.4 *(64K x 16 MTP k=2)* | **1,344.7** | 1,591.5 MTP *(904.8 1-tok)* | **84.5%** *(148.6% 1-tok)* | **1.78x** |
| `decode.chat.x16` | 624.1 *(64K x 16 MTP k=2)* | **1,231.7** | 1,591.5 MTP *(904.8 1-tok)* | **77.4%** *(136.1% 1-tok)* | **1.97x** |
| `cold.8192` | 12,356.4 *(139K x 2 LM-only)* | **13,785.0** | 37,408 | **36.9%** | **1.12x** |
| `cold.32768` | 11,873.3 *(139K x 2 LM-only)* | **14,385.8** | 37,127 | **38.7%** | **1.21x** |
| `cold.131072` | 11,827.0 *(139K x 2 LM-only)* | **14,024.2** | 36,645 | **38.3%** | **1.19x** |

vLLM 0.34.0 OOMs at `262K x 16` (both with vision on: max 227K, and with `--language-model-only`: max 205K).
TensorFold `default` boots `262K x 16` with `--vision` on a single 96 GB card (10.50 GiB shared KV pool, 3.9+ GiB
headroom) and clears vLLM 0.34.0 by **1.12x–1.21x** on cold prefill (8K–128K) and **1.48x–1.97x** on decode.

### 1x DGX Spark (GB10, `beta`)

The `on.gb10x1` override is **beta**: it has not yet been gated on a Spark (Spark host occupied during this cycle), so
there are no new Spark numbers here until its receipts land. Earlier Spark and vLLM 0.34.0 comparisons on the
pre-promotion profiles are in the [recipe README](qwen-flash-abliterated-rtx6000x1/README.md#the-prefill-levers).

### Quality, score card and hash attribution

#### Shared quality gates (`recipe gate` + `recipe scorecard`: `main` `default` vs new `default`)

| Configuration | Grounded (`office-grounded`) | Tools (`office-tools`) | MMLU-200 (`testkit:mmlu200`) | Code / chat token hashes |
| --- | ---: | ---: | ---: | --- |
| `main` `default` (16K x 16, `--precision full`) | **17/17** right, 0/13 fabricated | **8/8 PASS** | **170/200** (85.0%) | `80a5e186a17c` / `9b016afeff58` |
| Earlier `moe-fp4` stack (`GDN_WY` v3.1, `--precision checkpoint`) | **17/17** right, 0/13 fabricated | 7/8 FAIL (`fx-convert`) | 164/200 (82.0%) | `8718a0f54758` / `71ca0ada79b2` |
| **New `default`** (`cf2e9ef4`, 262K x 16, `--precision checkpoint`, `--vision`, **`GDN_WY` v3.4**) | **17/17** right, 0/13 fabricated | **8/8 PASS** | **163/200** (81.5%, bar 0.70) | `34219001188d` / `1c57315dbcfa` *(18/18 equal)* |
| *Bisection: new `default` without `TF_FLASHNEXT_GDN_WY`* | **17/17** right, 0/13 fabricated | **8/8 PASS** | 167/200 (83.5%) | `e1a69883ea03` / `1d2e3453781a` |
| *Bisection: `--precision full` + `MOE_RT4` (`GDN_WY` v3.1)* | **17/17** right, 0/13 fabricated | 7/8 FAIL (`fx-convert`) | 169/200 (84.5%) | `395e61e85476` / `b503ba66daa9` |

- **Why token hashes changed vs `main`:** `main`'s `default` runs `--precision full` (W4A16) with no prefill levers.
  Promoting `--precision checkpoint` (W4A4) and the prefill stack with `patches/gdn-wy-v34` (exact FP32 normalized
  `q/k` front + 16-bit BF16x2 `pl3`, fixing the BF16 WY precision loss that broke `fx-convert`) moved `code`
  `80a5e186a17c -> 34219001188d` and `chat` `9b016afeff58 -> 1c57315dbcfa`. All decode and capacity patches
  (`dynkv-x16`, `attn-lanes-paged`, `decode-fast`: `intra8 SK=8`, pre-route `shared + quant4` overlap, `fp8 sk4`,
  MTP `HeadKey` graph, stack mmap gather, race-free SM12x PDL) change **zero** tokens (**18/18** recorded hashes and
  the 262K long-context hash `2c22ce245c02` are bit-exact unchanged).
- **Quality verdict (9/9 official `recipe gate` PASS):** `grounded` ties `main` (**17/17** right, **0/13** fabricated),
  `tools` ties `main` (**8/8 PASS**, `fx-convert` restored by `GDN_WY` v3.4), and `MMLU-200` (`163/200` = 81.5% vs
  `main` `170/200` = 85.0%) passes the 0.70 bar with the ~3.5 pp delta attributable primarily to `--precision checkpoint`
  (NVFP4 activation quantization) rather than any decode or capacity patch.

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
  30-minute `default` soak STABLE on a 6000 (1,663 requests, 0 failed, 6.56 GiB min free VRAM, probe hashes constant;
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
