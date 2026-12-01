# Recipe Kit v2 Plan

The recipe kit is a **template**. Each recipe repository is a self-contained copy of the kit plus one model's recipe
directory, carrying our best settings without pinning an external kit repository. Template improvements flow into
copies through `recipe template-diff` and `recipe sync`.

## Design rule: two core interfaces

Every recipe splits its configuration cleanly into two interfaces and keeps toggles deployment-only:

1. **Hardware** (speed and the device set): GPU arch or arches (`sm_120`, `sm_121`, `gfx1201`, `apple`), card count,
   interconnect topology (PCIe P2P, NVLink, RoCE, NUMA), multi-card comm env (such as `NCCL_P2P_LEVEL=SYS`), memory
   floor, board power cap, NVMe offload budget (`[nvme]`: path, capacity budget, min-free and daily write caps,
   RAM cache budget, and measured read GB/s), and **measured roofline ceilings** (`[roofline]`: Tensor Core TFLOP/s per
   precision `fp4_tflops`/`fp8_tflops`/`bf16_tflops`, `dram_gbps`, and `l2_gbps`, measured by `recipe roofline-probe`
   with receipt provenance rather than spec sheets). One recipe may list several hardware targets and build or serve for
   whichever machine it runs on.
2. **Model exacts** (the model and its weights): quantization, parameter count, layer and head shapes, weights revision
   and checksums, supported `modalities` (`["text"]`, `["text", "image"]`, ...), native `max_context` and
   `rope_scaling`, roofline cost model (`[model.roofline]`: per-token prefill FLOPs, decode active bytes, and kernel
   family ceilings), and sharding rules (which dimensions must divide by TP/PP, which replicate across uneven cuts,
   which split unevenly, and head padding multiples).

**Deployment toggles only:** TP, PP, card count, concurrent streams (`--parallel`), port, and NVMe/prompt-cache path
override. Speed levers, vision input on multimodal models, and long-context NVMe offload (>= 256K per stream, 1M where
the model supports it) are defaults, never user-facing toggles: every passing lever is always on in `default`;
unmeasured candidates stay in expiring `[arm.*]` tables.

## Alignment with TP=X engines

An engine that shards by a runtime `Shard` description (balanced query/value heads, replicated KV/key heads across
uneven cuts, uneven expert ranges, rotating shared expert, padded vocab head) makes TP and PP runtime topology settings
on one recipe rather than separate 1x and Nx recipes or patch series:

- At `tp = 1, pp = 1`, `recipe serve` emits no `--tp` or `--pp` flag, reproducing single-card launches verbatim.
- At `tp > 1` or `pp > 1`, `recipe serve`, `gate`, `bench` and `soak` accept `--tp N` and `--pp M`, check them against
  the recipe's declared `[topology]` and `[model.sharding]`, and pin `tp * pp` ranks.
- Because `tp > 1` sums partials in fixed rank order, each topology degree carries its own expected rows in
  `gates/hashes.json` (e.g. `default@tp2`, `default@tp3`, or `tp2`, `tp3`), falling back cleanly to `default` and `*`.

## Pull request sequence

Each work item lands in its own pull request with tests that fail without it and zero hot-path overhead.

| # | Area | Schema / CLI / Behaviour |
| --- | --- | --- |
| 1 | **TP/PP topology on one recipe** | Add `[topology]` (`tp = [1, 2, 3]`, `pp = [1, 2]`). Allow runtime `--tp` / `--pp` on `serve`, `gate`, `bench` and `soak`; allow combined `{ tensor = T, pipeline = P }` (`ranks = T * P`); validate declared and runtime topology against `[topology]` (rule `C6`); support per-topology hash rows in `gates/hashes.json`. |
| 2 | **Two core interfaces** | Add `[hardware] profiles = [...]` (multiple hardware targets per recipe) with host GPU detection and binary-capability fallback so `recipe prepare` injects `{GPU}` and `recipe serve` picks the matching hardware target (including per-hardware deployment overrides `[profile.<name>.on.<hw>]`) with no hand-written command. Add `[model]` exacts and `sharding` rules validated against `[topology]` by `recipe check`. Ship `hardware/rtx6000x1.toml`. |
| 3 | **Profiles: `default` plus `beta`** | Keep `default` (the one shipped, fastest gated profile) and optional `beta` (early work not yet gated). Remove profile-zoo scaffolding from `templates/recipe/` and `recipe new`. Enforce rule `C10`: `beta` may never appear in `ships`, and v2 manifests (`[kit] schema = 2`) reject profile names outside `default` and `beta`; experiments stay in expiring `[arm.*]` tables. |
| 4 | **Shipped prompt-cache gates and soak** | Never run gates, soak or bench with `--prompt-cache-gib 0`; refuse targets that disable the prompt cache. Always run a `resumed == fresh` cache-parity check on the single shipped server (new `cache_parity` gate with planted fault, soak parity check, and per-cold-size ABBA parity check). Wait for abandoned requests to drain in `soak.quiet()` before probing. |
| 5 | **Receipt-generated README results** | Stamp every receipt with a redacted `machine` record (`gpu_sku`, `gpu_count`, `power_cap_w`, `topology`, `tp`, `pp`). Add `recipe results RECEIPTS... [--write README.md] [--check README.md]` to render verified bench, gate and soak tables between `<!-- recipe:results:start -->` and `<!-- recipe:results:end -->` so no number without a receipt can pass CI. |
| 6 | **Multi-card hardware settings** | Support `[comm] multi_card_env` and `[chip] max_ranks` / `sku` / `memory_gib` on hardware profiles so one hardware entry (`rtx6000`, `gb10`, `r9700`, plus fixed-count entries including `rtx6000x3`) applies multi-card settings such as `NCCL_P2P_LEVEL=SYS` (+13% prefill at TP=2 on 2x RTX PRO 6000) automatically whenever `ranks > 1` and omits them at 1 rank. |
| 7 | **Template sync** | Add `recipe template-diff [--from KIT] [DEST] [--patch]` and `recipe sync [--from KIT] [DEST] [--dry-run] [--prune]` to diff and apply template-owned files (`bin/`, `kit/`, `testkit/`, `hardware/`, `templates/`, `scripts/`, `tests/`, `Makefile`, `pyproject.toml`, `CONTRIBUTING.md`, kit docs, mapping `README.md` to `docs/KIT.md`) while preserving recipe-owned files and recording `.kit-sync.json`. |
| 8 | **Subdirectory publish and self-pin** | Teach `recipe publish` to resolve `git rev-parse --show-toplevel`, check and archive a recipe stored in a subdirectory of a copy repo without clashing with the repo's `kit/`, and read repo-root and recipe-root scrub lists. Fix self-pinning in `revision.require`: accept `[kit] rev = "self"` on clean copy checkouts, and accept a 40-hex ancestor `[kit] rev` when the kit paths have no diff against `HEAD`. |
| 9 | **R9700 copy fixes** | Fold in `env.get("NAME")` scanning for C8 (`SCAN = 3`), `[arm.*] flags` so experiment arms can set or drop serve flags, `Makefile` whitespace check fallback when `origin/main` is absent and `*.patch` exclusion, `scripts/real_names.py` scoped to template parts (`TEMPLATE_PARTS`), `.recipe/` in `.gitignore`, and `make test` running hosted recipe test suites. |
| 10 | **Recipe copy syncs** | Sync existing recipe copies to kit v2 via `recipe sync`, adopt `[kit] rev = "self"`, multi-hardware `[hardware] profiles`, `[topology]`, and `[model]` exacts while preserving recipe-owned files. |
| 11 | **Image input on by default** | Add `modalities` to `[model]` exacts. Whenever the model carries a vision tower (`"image"` in `modalities`) and the engine supports it, `default` serves image input with no user flag (`--vision` rendered automatically). Report missing tower or missing engine vision support clearly in `recipe check` (rule `C11`) and `compat.check` — never silently. Gate multimodal models with image prompts in `gates/hashes.json` (`kind = "image"`) and evals. |
| 12 | **Long context through NVMe offload by default** | Add `max_context` and `rope_scaling` to `[model]` exacts and `[nvme]` (`path`, `capacity_gib`, `min_free_gib`, `daily_gib`, `ram_cache_gib`, `read_gbps`) to hardware profiles. Every stream gets at least 256K (`262144`) context — preferring 1M (`1048576`) where the model's `max_position_embeddings` and RoPE scaling support it — with KV paging, host-kept states and NVMe disk offload (`--prompt-cache-disk`, `--spill-gib`, `--learn-*`) on by default rather than split into a separate long-context profile. Runtime `--parallel N` adjusts paging/offload budgets and never shrinks context below 256K (rule `C12`). Gate with short-prompt no-regression ABBA, 256K (and 1M where supported) long-context probes, `resumed == fresh` parity and soak. |
| 13 | **Roofline reporting** | Add `[roofline]` (`fp4_tflops`, `fp8_tflops`, `bf16_tflops`, `dram_gbps`, `l2_gbps`, `source = "measured"`, `receipt`) to hardware profiles and `[model.roofline]` to model exacts; refuse spec-sheet ceilings. Add `recipe roofline-probe` microbenchmark (CUDA/HIP or `--mock`) writing a verified `kind = "roofline"` receipt and updating `hardware/*.toml` with `--write`. Stamp `% of roof` into bench receipts (prefill vs compute ceiling, decode x1 vs DRAM bandwidth ceiling, and per-family `% of roof` when an `nsys` kernel-family breakdown is attached via `--nsys`) and render `% of roof` (plus per-family tables) in `recipe results`. Enforce that recipe README results tables carry `% of roof` in `recipe results --check` and `recipe check` (rule `C13`). |

## Verification contract

Every PR in this plan must pass before merge:

- `make check` and `make check-full` (ruff lint/format, shellcheck, unit tests, testkit tests, full stand-in gate/bench/soak/bundle tests, import boundary, publish-check scrub, real-names scan, 600-line limit, whitespace check);
- `bin/recipe check` on the fixtures and template;
- `bin/recipe publish-check .`;
- `gitleaks` with zero leaks on the PR commits.
